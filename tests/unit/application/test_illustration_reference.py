"""Unit and persistence tests for bounded reusable illustration registry (`P2.T3`, `ALG-02`)."""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from linguary.adapters.config import AppSettings, CheckSettings, LLMSettings, ReadingSettings, StorageSettings
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm.openai_compatible import serialize_request
from linguary.adapters.llm.payloads import parse_payload
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.analysis_pass_cache import encode_pass
from linguary.application.context_builder import ContextBuilder, source_text_for_model
from linguary.application.illustration_context import (
    REPAIR_RESERVE_BYTES,
    IllustrationContext,
    closed_traits_for_kind,
    compact_repair_summary,
    pack_items_by_wire_budget,
    resolve_quote_anchor,
)
from linguary.application.illustration_chapter import IllustrationChapter
from linguary.application.illustration_dto import (
    IllustrationAliasDecisionDTO,
    IllustrationAliasResponse,
    IllustrationCandidateEventV2DTO,
    IllustrationCandidatesV2Response,
    IllustrationDesignBatchItemDTO,
    IllustrationDesignBatchV2Response,
    IllustrationDesignResponse,
    IllustrationDesignV2Response,
    IllustrationDesignTraitDTO,
    IllustrationExtractResponse,
    IllustrationExtractV2Response,
    IllustrationFactDTO,
    IllustrationMentionDTO,
    IllustrationFactV2DTO,
    IllustrationFormEvidenceDTO,
    IllustrationMentionV2DTO,
    IllustrationPromptV2Response,
    IllustrationSelectionReasonDTO,
    IllustrationSelectionResponse,
    IllustrationVisualPartDTO,
    TextEvidenceDTO,
)
from linguary.application.illustration_reference import (
    IllustrationReference,
    _build_bounded_design_input,
    build_alias_candidate_pairs,
    resolve_appearance_with_design_fallback,
    resolve_verdict_graph_clusters,
)
from linguary.application.illustrations import IllustrationService
from linguary.application.illustration_source import (
    IllustrationSource,
    _pass_model_dependencies,
)
from linguary.application.token_budget import narrative_max_fragment_blocks_for
from linguary.application.llm_dto import (
    NarrativeAnalysisResponse,
    QuotedSceneResponse,
)
from linguary.application.ports.illustrations import RequestWireSizer, RequestWireSnapshot
from linguary.application.ports.llm import LLMClient, LLMRequest, LLMResponse, LLMResponseKind
from linguary.application.ports.persistence import BookRecord
from linguary.composition.book_runtime import conditions_payload
from linguary.composition.illustration_runtime import IllustrationRuntime
from linguary.composition.migrations import apply_migrations
from linguary.composition.runtime_settings import RuntimeGeneration, RuntimeSettings
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    InlineAnnotation,
    InlineAnnotationType,
    SourceReference,
    SupportStatus,
    TaskStatus,
    TaskType,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustrations import (
    ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
    LEGACY_ILLUSTRATION_POLICY_VERSION,
    TIMELESS_POSITION_KEY,
    IllustrationGenerationState,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
    IllustrationValidationError,
    format_position_key,
)
from linguary.domain.llm_log import LLMCallStage
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy


class _ScriptedClient(LLMClient):
    """Deterministic stub client recording every physical `LLMRequest`."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.requests: list[LLMRequest[Any]] = []

    async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
        self.requests.append(request)
        payload = self._handler(request, len(self.requests))
        return LLMResponse(
            payload=payload,
            raw_content="",
            model="gpt-5-mini",
            provider="fake",
        )


def _evidence(block: dict[str, Any], excerpt: str, occurrence: int = 1) -> TextEvidenceDTO:
    return TextEvidenceDTO(block["block_id"], block["text"], excerpt, occurrence)


def _same_entity_aliases(data: dict[str, Any]) -> IllustrationAliasResponse:
    return IllustrationAliasResponse(decisions=tuple(
        IllustrationAliasDecisionDTO(pair["pair_id"], "same_entity", ()) for pair in data["pairs"]
    ))


def _real_sizer(model: str = "gpt-5-mini") -> RequestWireSizer:
    settings = LLMSettings(
        provider="openai_compatible",
        base_url="https://api.openai.com/v1",
        model=model,
        api_key="test-key",
        temperature=0.2,
        max_output_tokens=4096,
    )

    class _Sizer:
        def measure(self, request: LLMRequest[Any]) -> RequestWireSnapshot:
            wire = serialize_request(
                request, settings, include_openrouter_provider=False, explicit_cache=False
            )
            return RequestWireSnapshot(
                sha256=sha256(wire).hexdigest(),
                size_bytes=len(wire),
            )

    return _Sizer()


@dataclass
class _Harness:
    uow: SqlAlchemyUnitOfWork
    source: IllustrationSource
    runtime: IllustrationRuntime
    client: _ScriptedClient
    book_id: str
    conditions_id: str
    source_sha: str


def _seed_book_with_narrative(
    tmp_path: Path,
    *,
    sections_blocks: list[tuple[str, str, list[tuple[str, str]]]],
    handler: Any,
    policy: IllustrationPolicy | None = None,
    book_id: str = "book-ref",
) -> _Harness:
    db = tmp_path / f"{book_id}.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    source_sha = "a" * 64
    conditions_id = "11111111-1111-4111-8111-111111111111"

    doc_sections: list[DocumentSection] = []
    for s_idx, (sec_id, title, blocks_spec) in enumerate(sections_blocks):
        blocks = tuple(
            DocumentBlock(
                id=b_id,
                section_id=sec_id,
                type=BlockType.PARAGRAPH,
                order=b_idx,
                text=b_text,
                source_reference=SourceReference(f"Text/ch{s_idx}.xhtml", f"p[{b_idx}]"),
                support_status=SupportStatus.SUPPORTED,
            )
            for b_idx, (b_id, b_text) in enumerate(blocks_spec)
        )
        doc_sections.append(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                order=s_idx,
                title=title,
                source_resource_path=f"Text/ch{s_idx}.xhtml",
                blocks=blocks,
            )
        )

    document = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Test Novel"),
        source_language="en",
        target_language="ru",
        sections=tuple(doc_sections),
    )

    epub_file = tmp_path / f"{book_id}.epub"
    epub_file.write_bytes(b"fake-epub-content")
    book = BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Test Novel"),
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_file),
        created_at=datetime(2026, 11, 1, tzinfo=UTC),
    )
    app_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key="test-key",
            temperature=0.2,
            max_output_tokens=4096,
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    prompts_version = int(cond_payload["versions"]["prompts"])

    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(
            version=1, strategy=NameTranslationStrategy.SOUND
        ),
        reader_level="b1",
    )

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

        # Save valid full NARRATIVE passes matching IllustrationSource cryptographic checks.
        model_deps = _pass_model_dependencies(cond_payload)
        max_frag_blocks = narrative_max_fragment_blocks_for(
            cond_payload["llm_parameters"]
        )
        for sec in doc_sections:
            first_block_id = sec.blocks[0].id
            last_block_id = sec.blocks[-1].id
            narrative = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм повествования.",
                chapter_summary=f"In {sec.title} the characters appear inside the quiet stone hall.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(
                    QuotedSceneResponse(
                        start_block_id=first_block_id,
                        end_block_id=last_block_id,
                        summary=f"Сцена разворачивается в разделе {sec.title} в тихом зале.",
                        location="Большой зал",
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
                "parallel_batch": False,
                "seed_active": False,
                "user_decisions": [],
                "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            output_sha = canonical_sha(encoded)
            input_sha = ctx_builder.narrative_input_sha256(
                document,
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
                    output_sha256=output_sha,
                    conditions_id=conditions_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )

        settings = IllustrationSettings(
            enabled=True,
            max_per_chapter=3,
            model_reference="gpt-5-mini",
            model_prompts="gpt-5-mini",
            policy=policy or IllustrationPolicy(),
        )
        tx.illustrations.save_settings(book_id, expected_revision=0, settings=settings)

    client = _ScriptedClient(handler)

    def _gen_factory(candidate: AppSettings, *, conditions: Any = None) -> RuntimeGeneration:
        del conditions
        return RuntimeGeneration(
            settings=candidate,
            configured_client=None,  # type: ignore[arg-type]
            analysis=None,  # type: ignore[arg-type]
            processing=None,  # type: ignore[arg-type]
            regeneration=None,  # type: ignore[arg-type]
        )

    rt_settings = RuntimeSettings(
        app_settings, _gen_factory(app_settings), revision=1, generation_factory=_gen_factory
    )
    runtime = IllustrationRuntime(
        runtime_settings=rt_settings,
        rate_limiter=None,
        unit_of_work=uow,
        injected_client=client,
    )
    source = IllustrationSource(
        language_detector=Py3LangidDetector(),
        source_digest_fn=lambda _p: source_sha,
    )
    return _Harness(
        uow=uow,
        source=source,
        runtime=runtime,
        client=client,
        book_id=book_id,
        conditions_id=conditions_id,
        source_sha=source_sha,
    )


def _create_and_plan(
    harness: _Harness, *, chapter: IllustrationChapter | None = None,
) -> tuple[IllustrationReference, str]:
    ref = IllustrationReference(
        harness.uow,
        source=harness.source,
        runtime=harness.runtime,
        sleep_fn=_noop_sleep,
        plan_chapter_scopes=chapter.plan_chapter_scopes if chapter is not None else None,
    )
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert snap.ready and snap.manifest is not None and snap.manifest_sha256 is not None
        assert head.settings_id is not None
        gen, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key=f"req-{harness.book_id}-{head.settings_id}",
            source_sha256=harness.source_sha,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen = tx.illustrations.seal_manifest(
            harness.book_id,
            gen.id,
            manifest=snap.manifest,
            manifest_sha256=snap.manifest_sha256,
        )
        gen = tx.illustrations.update_generation_state(
            harness.book_id, gen.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        ref.plan_scopes(tx, gen, snap)
        return ref, gen.id


async def _noop_sleep(_seconds: float) -> None:
    return None


async def _drain_ref_tasks(
    harness: _Harness, ref: IllustrationReference, *, chapter: IllustrationChapter | None = None,
) -> int:
    handlers = {TaskType.PREPARE_ILLUSTRATION_REFERENCE: ref.run_task}
    if chapter is not None:
        handlers[TaskType.PREPARE_CHAPTER_ILLUSTRATIONS] = chapter.run_task
    ran = 0
    while True:
        with harness.uow.transaction() as tx:
            pending = [
                t
                for t in tx.tasks.list_for_book(harness.book_id)
                if t.task_type in handlers and t.status is TaskStatus.PENDING
            ]
        if not pending:
            break
        for task in pending:
            with harness.uow.transaction() as tx:
                running = task.start()
                tx.tasks.save(running)
            await handlers[task.task_type](running)
            ran += 1
    return ran


def test_position_key_numeric_order_ch10_after_ch2_and_bounds_bool_validation() -> None:
    ch2 = format_position_key(2, 15, 40)
    ch10 = format_position_key(10, 1, 0)
    assert ch2 < ch10
    assert ch2 == "000002:000015:00000040"
    assert ch10 == "000010:000001:00000000"
    assert TIMELESS_POSITION_KEY == "000000:000000:00000000"

    for bad_args in (
        (True, 0, 0),
        (0, False, 0),
        (0, 0, True),
        (-1, 0, 0),
        (0, -1, 0),
        (0, 0, -1),
        (1_000_000, 0, 0),
        (0, 1_000_000, 0),
        (0, 0, 100_000_000),
    ):
        with pytest.raises(IllustrationValidationError):
            format_position_key(*bad_args)  # type: ignore[arg-type]


async def test_huge_single_fact_fails_before_http(tmp_path: Path) -> None:
    huge_text = "Alice wore a vast cloak " + ("with golden embroidery " * 2000)
    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Chapter 1", [("b-huge", huge_text)])],
        handler=lambda _req, _n: (_ for _ in ()).throw(AssertionError("HTTP must not be called")),
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert len(harness.client.requests) == 0
    with harness.uow.transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        assert gen is not None
        assert gen.calls_reserved == 0
        assert gen.calls_sent == 0
        assert gen.state is IllustrationGenerationState.FAILED
        assert gen.reason_code == IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value
        scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
        assert len(scopes) == 1
        assert scopes[0].state is IllustrationScopeState.FAILED
        assert scopes[0].reason_code == IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value


def test_repair_turn_fits_wire_byte_cap_on_maximally_packed_page_without_raw_echo() -> None:
    policy = IllustrationPolicy()
    sizer = _real_sizer()
    items = [
        {
            "source_unit_id": f"sec-1:scene:{i}",
            "blocks": [{"block_id": f"b-{i}", "text": f"Paragraph {i}: " + ("word " * 120)}],
        }
        for i in range(70)
    ]

    def _build(page: Any) -> LLMRequest[Any]:
        return IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
            stage=IllustrationScopeStage.EXTRACT,
            input_payload={"units": list(page)},
            book_id="book-1",
            conditions_id="11111111-1111-4111-8111-111111111111",
            policy=policy,
        )

    pages = pack_items_by_wire_budget(
        items, build_request=_build, sizer=sizer, target_bytes=policy.initial_target_bytes
    )
    assert len(pages) >= 2
    first_page = pages[0]
    base_req = _build(first_page)
    base_bytes = sizer.measure(base_req).size_bytes
    assert base_bytes <= policy.max_request_bytes - REPAIR_RESERVE_BYTES

    long_repair = compact_repair_summary(
        "Цитаты неоднозначны и не совпадают с текстом " * 40,
        details=("повторная цитата " * 30,),
    )
    assert len(long_repair.encode("utf-8")) <= 1024
    repair_req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
        stage=IllustrationScopeStage.EXTRACT,
        input_payload={"units": list(first_page)},
        book_id="book-1",
        conditions_id="11111111-1111-4111-8111-111111111111",
        policy=policy,
        repair_summary=long_repair,
    )
    assert repair_req.repair_turns == ((None, long_repair),)
    repair_bytes = sizer.measure(repair_req).size_bytes
    assert repair_bytes <= policy.max_request_bytes


async def test_complete_false_splits_composite_and_fails_atomic(tmp_path: Path) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            units = data["units"]
            blocks = [b for u in units for b in u["blocks"]]
            # Return complete=False when >1 block (composite), and also for b-atomic!
            if len(blocks) > 1:
                return IllustrationExtractV2Response(
                    mentions=(), facts=(), covered_source_unit_ids=(), complete=False
                )
            if blocks[0]["block_id"] == "b-atomic":
                return IllustrationExtractV2Response(
                    mentions=(), facts=(), covered_source_unit_ids=(), complete=False
                )
            return IllustrationExtractV2Response(
                mentions=(),
                facts=(),
                covered_source_unit_ids=(units[0]["source_unit_id"],),
                complete=True,
            )
        raise AssertionError(f"unexpected kind {req.kind}")

    # Composite case (2 blocks -> splits into 2 leaves -> succeeds!)
    h1 = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-1", "Ch 1", [("b-1", "Alice entered the room."), ("b-2", "Bob waved.")])
        ],
        handler=_handler,
        book_id="book-comp",
    )
    ref1, gen1 = _create_and_plan(h1)
    await _drain_ref_tasks(h1, ref1)
    with h1.uow.transaction() as tx:
        scopes = tx.illustrations.list_scopes(gen1, stage=IllustrationScopeStage.EXTRACT)
        states = [s.state for s in scopes]
        assert IllustrationScopeState.SPLIT in states
        assert states.count(IllustrationScopeState.ACCEPTED) == 2
        g = tx.illustrations.get_generation(h1.book_id, gen1)
        assert g is not None and g.registry_sha256 is not None

    # Atomic case (1 block -> complete=False -> fails atomic_input_too_large)
    h2 = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Ch 1", [("b-atomic", "Single atomic block.")])],
        handler=_handler,
        book_id="book-atom",
    )
    ref2, gen2 = _create_and_plan(h2)
    await _drain_ref_tasks(h2, ref2)
    with h2.uow.transaction() as tx:
        scopes = tx.illustrations.list_scopes(gen2, stage=IllustrationScopeStage.EXTRACT)
        assert len(scopes) == 1
        assert scopes[0].state is IllustrationScopeState.FAILED
        assert scopes[0].reason_code == IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value


async def test_complete_true_missing_covered_units_rejected(tmp_path: Path) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        # Always omits covered_source_unit_ids while claiming complete=True.
        return IllustrationExtractV2Response(
            mentions=(), facts=(), covered_source_unit_ids=(), complete=True
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Ch 1", [("b-1", "Alice walked quietly.")])],
        handler=_handler,
        policy=IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=3),
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    # 1 initial call + 1 repair call = 2 calls, then fails model_output_invalid.
    assert len(harness.client.requests) == 2
    assert "covered_source_unit_ids" in harness.client.requests[1].repair_turns[0][1]
    with harness.uow.transaction() as tx:
        scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
        assert scopes[0].state is IllustrationScopeState.FAILED
        assert scopes[0].reason_code == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value


async def test_ambiguous_repeated_quote_and_footnote_marker_resolution(tmp_path: Path) -> None:
    # 1. Footnote marker resolution unit check
    footnote_block = DocumentBlock(
        id="b-fn",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text="Alice1 stepped into the quiet stone hall.",
        source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
        support_status=SupportStatus.SUPPORTED,
        inline_annotations=(
            InlineAnnotation(
                type=InlineAnnotationType.FOOTNOTE_REFERENCE,
                start=5,
                end=6,
                target="fn-1",
            ),
        ),
    )
    assert source_text_for_model(footnote_block) == "Alice stepped into the quiet stone hall."
    resolved = resolve_quote_anchor(
        footnote_block, "stepped into the quiet stone hall", section_order=1, block_order=0
    )
    assert resolved.status == "resolved"
    assert resolved.anchor is not None
    assert footnote_block.text[resolved.anchor.start : resolved.anchor.end] == resolved.anchor.quote
    assert resolved.anchor.start == 7
    assert resolved.position_key == format_position_key(1, 0, 7)

    # 2. Ambiguous repeated quote triggers repair and resolves via the second occurrence in a unique outer quote
    text = "The red coat hung there. Later Alice put on the red coat by the door."

    def _handler(req: LLMRequest[Any], call_no: int) -> IllustrationExtractV2Response:
        assert req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT
        unit, = json.loads(req.input_text)["units"]
        block, = unit["blocks"]
        return IllustrationExtractV2Response(
            mentions=(IllustrationMentionV2DTO("m1", "Alice", "person", None, _evidence(block, "Alice"), None),),
            facts=(IllustrationFactV2DTO(
                "f1", "m1", "episodic", "В красном пальто", "Wearing a red coat", ("upper",), "set",
                TextEvidenceDTO(block["block_id"], "red coat", "red coat", 1)
                if call_no == 1 else _evidence(block, "red coat", 2),
            ),),
            covered_source_unit_ids=(unit["source_unit_id"],),
            complete=True,
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Ch 1", [("b-rep", text)])],
        handler=_handler,
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert len(harness.client.requests) == 2
    assert "повторяется" in harness.client.requests[1].repair_turns[0][1]
    with harness.uow.transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        assert gen is not None and gen.registry_sha256 is not None
        facts, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.FACT)
        assert len(facts) == 1
        assert facts[0].payload["quote"] == "red coat"
        assert facts[0].payload["char_start"] == text.rindex("red coat")
        assert facts[0].position_key == format_position_key(0, 0, text.rindex("red coat") + len("red coat"))


async def test_split_depth_call_limit_and_scope_limit_exhausted(tmp_path: Path) -> None:
    def _always_incomplete(_req: LLMRequest[Any], _n: int) -> Any:
        return IllustrationExtractV2Response(
            mentions=(), facts=(), covered_source_unit_ids=(), complete=False
        )

    # 1. split_depth_exhausted (max_split_depth=1 with 4 blocks -> depth 0 splits to depth 1, depth 1 fails)
    h_depth = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            (
                "sec-1",
                "Ch 1",
                [(f"b-{i}", f"Sentence number {i} in the hall.") for i in range(4)],
            )
        ],
        handler=_always_incomplete,
        policy=IllustrationPolicy(max_split_depth=1),
        book_id="book-depth",
    )
    ref_d, gen_d = _create_and_plan(h_depth)
    await _drain_ref_tasks(h_depth, ref_d)
    with h_depth.uow.transaction() as tx:
        gen = tx.illustrations.get_generation(h_depth.book_id, gen_d)
        assert gen is not None and gen.registry_sha256 is None
        failed = tx.illustrations.list_scopes(gen_d, state=IllustrationScopeState.FAILED)
        assert failed and all(
            s.reason_code == IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value for s in failed
        )

    # 2. scope_limit_exhausted (max_scopes_per_generation=2: 1 root + 2 children > 2)
    h_scope = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-1", "Ch 1", [("b-1", "First line."), ("b-2", "Second line.")])
        ],
        handler=_always_incomplete,
        policy=IllustrationPolicy(max_scopes_per_generation=2),
        book_id="book-scope-lim",
    )
    ref_s, gen_s = _create_and_plan(h_scope)
    await _drain_ref_tasks(h_scope, ref_s)
    with h_scope.uow.transaction() as tx:
        gen = tx.illustrations.get_generation(h_scope.book_id, gen_s)
        assert gen is not None and gen.registry_sha256 is None
        failed = tx.illustrations.list_scopes(gen_s, state=IllustrationScopeState.FAILED)
        assert len(failed) == 1
        assert failed[0].reason_code == IllustrationReasonCode.SCOPE_LIMIT_EXHAUSTED.value

    # 3. call_limit_exhausted (max_calls_per_generation=1 with 2 scenes that split -> 2nd call blocked)
    h_call = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-1", "Ch 1", [("b-1", "First line."), ("b-2", "Second line.")])
        ],
        handler=_always_incomplete,
        policy=IllustrationPolicy(max_calls_per_generation=1),
        book_id="book-call-lim",
    )
    ref_c, gen_c = _create_and_plan(h_call)
    await _drain_ref_tasks(h_call, ref_c)
    with h_call.uow.transaction() as tx:
        gen = tx.illustrations.get_generation(h_call.book_id, gen_c)
        assert gen is not None and gen.registry_sha256 is None
        assert gen.calls_sent == 1
        failed = tx.illustrations.list_scopes(gen_c, state=IllustrationScopeState.FAILED)
        assert failed and all(
            s.reason_code == IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value for s in failed
        )


async def test_no_unbounded_final_merge(tmp_path: Path) -> None:
    sections = [
        (f"sec-{i}", f"Chapter {i}", [(f"b-{i}", f"Hero{i}, a figure with a narrow face, watched. Hero{i} waited.")])
        for i in range(1, 5)
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            unit, = data["units"]
            block, = unit["blocks"]
            name = block["text"].split(",", 1)[0]
            form = IllustrationFormEvidenceDTO(
                "human", "figure", None, _evidence(block, "a figure with a narrow face"),
            )
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", name, "person", None, _evidence(block, name), form),
                    IllustrationMentionV2DTO("m2", name, "person", None, _evidence(block, name, 2), None),
                ),
                facts=(IllustrationFactV2DTO(
                    "f1", "m1", "permanent", "Узкое лицо", "Narrow face", ("face",), "set",
                    _evidence(block, "narrow face"),
                ),),
                covered_source_unit_ids=(unit["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            assert all(pair["left"]["name"] == pair["right"]["name"] for pair in data["pairs"])
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        if "cards" in data:
            assert req.contract_version == 3
            items = []
            for card in data["cards"]:
                fact, = card["facts"]
                assert fact["description_en"] == "Narrow face"
                items.append(IllustrationDesignBatchItemDTO(
                    card["card_id"], card["form_key"],
                    (IllustrationVisualPartDTO(("face",), "Narrow face", "source_fact", (fact["fact_id"],), None),),
                ))
            return IllustrationDesignBatchV2Response(tuple(items))
        fact, = data["facts"]
        assert fact["description_en"] == "Narrow face"
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("face",), "Narrow face", "source_fact", (fact["fact_id"],), None),),
        )

    harness = _seed_book_with_narrative(tmp_path, sections_blocks=sections, handler=_handler)
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    kinds = [r.kind for r in harness.client.requests]
    assert kinds == (
        [LLMResponseKind.ILLUSTRATION_EXTRACT] * len(sections)
        + [LLMResponseKind.ILLUSTRATION_ALIAS]
        + [LLMResponseKind.ILLUSTRATION_DESIGN]
    )
    sizer = _real_sizer()
    assert all(sizer.measure(r).size_bytes <= IllustrationPolicy().max_request_bytes for r in harness.client.requests)
    with harness.uow.transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        assert gen is not None and gen.registry_sha256 is not None
        entities, total = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.ENTITY
        )
        assert total == 4 and len(entities) == 4


def test_design_large_entity_facts_bounded_deterministically_and_closed_traits_by_kind() -> None:
    assert "hair" in closed_traits_for_kind("person")
    assert "architecture" not in closed_traits_for_kind("person")
    assert "architecture" in closed_traits_for_kind("location")
    assert "hair" not in closed_traits_for_kind("location")

    policy = IllustrationPolicy()
    sizer = _real_sizer()
    entity = {
        "entity_id": "ent-protagonist",
        "canonical_name": "Alice",
        "entity_kind": "person",
    }
    facts = [
        {
            "fact_id": f"perm-{i:03d}",
            "temporal_scope": "permanent",
            "position_key": format_position_key(1, i, 0),
            "description_ru": f"Постоянная черта {i}: длинное описание внешности героя " + ("x" * 180),
            "description_en": f"Permanent feature {i}: detailed character appearance " + ("y" * 180),
        }
        for i in range(15)
    ] + [
        {
            "fact_id": f"epi-{i:03d}",
            "temporal_scope": "episodic",
            "position_key": format_position_key(2, i, 0),
            "description_ru": f"Эпизодическая одежда {i}: " + ("z" * 240),
            "description_en": f"Episodic attire {i}: " + ("w" * 240),
        }
        for i in range(80)
    ]

    bounded1 = _build_bounded_design_input(
        entity=entity,
        facts=facts,
        sizer=sizer,
        book_id="b1",
        conditions_id="11111111-1111-4111-8111-111111111111",
        policy=policy,
    )
    bounded2 = _build_bounded_design_input(
        entity=entity,
        facts=list(reversed(facts)),
        sizer=sizer,
        book_id="b1",
        conditions_id="11111111-1111-4111-8111-111111111111",
        policy=policy,
    )
    assert bounded1 == bounded2
    req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_DESIGN,
        stage=IllustrationScopeStage.DESIGN,
        input_payload=bounded1,
        book_id="b1",
        conditions_id="11111111-1111-4111-8111-111111111111",
        policy=policy,
    )
    assert sizer.measure(req).size_bytes <= policy.initial_target_bytes
    included_ids = [f["fact_id"] for f in bounded1["facts"]]
    # All 15 permanent facts are prioritized ahead of episodic facts!
    assert all(f"perm-{i:03d}" in included_ids for i in range(15))
    assert bounded1["omitted_episodic_count"] > 0


async def test_alias_blocking_batched_and_same_name_not_identity(tmp_path: Path) -> None:
    # 7 mentions named "John" -> star + chain = 2*7 - 3 = 11 pairs -> fits in 1 ALIAS batch (<=16).
    # Model returns "different" for all pairs -> same name MUST NOT merge into one entity!
    sections = [
        (f"sec-{i}", f"Chapter {i}", [(f"b-{i}", f"John number {i} spoke quietly.")])
        for i in range(7)
    ]
    alias_batch_sizes: list[int] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            covered = []
            for u in data["units"]:
                covered.append(u["source_unit_id"])
                blk = u["blocks"][0]
                mentions.append(
                    IllustrationMentionV2DTO(
                        mention_id=f"m-{blk['block_id']}",
                        name="John",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(blk, "John"),
                        form=None,
                    )
                )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions),
                facts=(),
                covered_source_unit_ids=tuple(covered),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            pairs = data["pairs"]
            alias_batch_sizes.append(len(pairs))
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict="different", evidence_fact_ids=()
                    )
                    for p in pairs
                )
            )
        raise AssertionError(f"unexpected {req.kind}")

    harness = _seed_book_with_narrative(tmp_path, sections_blocks=sections, handler=_handler)
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert sum(alias_batch_sizes) == 11
    assert len(alias_batch_sizes) == 1
    assert all(1 <= sz <= 16 for sz in alias_batch_sizes)
    with harness.uow.transaction() as tx:
        entities, total = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.ENTITY
        )
        # Same name "John" was NOT auto-merged -> all 7 remain distinct entities!
        assert total == 7 and len(entities) == 7

    # Also verify subquadratic blocking: unrelated names produce 0 candidate pairs.
    unrelated = [
        {"mention_key": f"m{i}", "name": f"UniqueName{i}", "entity_kind": "person"}
        for i in range(50)
    ]
    assert build_alias_candidate_pairs(unrelated) == ()


def test_transitive_identity_conflict_triangle_order_independent_deterministic() -> None:
    nodes = ["A", "B", "C", "D"]
    same_base = [("A", "B"), ("B", "C"), ("A", "D")]
    diff_base = [("A", "C")]

    results = set()
    for same_perm in itertools.permutations(same_base):
        clusters = resolve_verdict_graph_clusters(
            nodes,
            same_edges=list(same_perm),
            diff_edges=diff_base,
        )
        results.add(clusters)
        # A and C MUST NEVER be in the same cluster, and bridge node B stays separate!
        for comp in clusters:
            assert not ("A" in comp and "C" in comp)
        assert ("B",) in clusters
        assert ("A", "D") in clusters
        assert ("C",) in clusters

    # Identical across all 6 permutations of edge order!
    assert len(results) == 1


async def test_saved_shards_resume_without_calls(tmp_path: Path) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            unit, = data["units"]
            block, = unit["blocks"]
            form = IllustrationFormEvidenceDTO("human", "woman", "adult", _evidence(block, "a woman with bright green eyes"))
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", "Alice", "person", None, _evidence(block, "Alice"), form),
                    IllustrationMentionV2DTO("m2", "Alice", "person", None, _evidence(block, "Alice", 2), None),
                ),
                facts=(IllustrationFactV2DTO(
                    "f1", "m1", "permanent", "Зелёные глаза", "Green eyes", ("face",), "set",
                    _evidence(block, "green eyes"),
                ),),
                covered_source_unit_ids=(unit["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        fact, = data["facts"]
        assert fact["description_en"] == "Green eyes"
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("face",), "Light eyes", "source_fact", (fact["fact_id"],), None),),
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Ch 1", [("b-1", "Alice, a woman with bright green eyes, watched. Alice waved.")])],
        handler=_handler,
    )
    ref, gen1 = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)
    calls_first = len(harness.client.requests)
    assert [request.kind for request in harness.client.requests] == [
        LLMResponseKind.ILLUSTRATION_EXTRACT,
        LLMResponseKind.ILLUSTRATION_ALIAS,
        LLMResponseKind.ILLUSTRATION_DESIGN,
    ]

    # Revoke gen1 and start gen2 under same settings/source -> all shards reused with 0 new calls!
    with harness.uow.transaction() as tx:
        tx.illustrations.revoke_generation(harness.book_id, gen1, reason_code="settings_changed")
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key="req-gen2",
            source_sha256=harness.source_sha,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(
            harness.book_id,
            gen2.id,
            manifest=snap.manifest,
            manifest_sha256=snap.manifest_sha256,
        )
        gen2 = tx.illustrations.update_generation_state(
            harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        ref.plan_scopes(tx, gen2, snap)
        gen2_after = tx.illustrations.get_generation(harness.book_id, gen2.id)
        assert gen2_after is not None and gen2_after.registry_sha256 is not None

    await _drain_ref_tasks(harness, ref)
    assert len(harness.client.requests) == calls_first  # Zero extra LLM calls!


def test_design_closed_traits_do_not_override_explicit_fact() -> None:
    explicit_facts = [
        {
            "fact_id": "f-eyes",
            "temporal_scope": "permanent",
            "description_ru": "Яркие зелёные глаза",
            "description_en": "Bright green eyes",
        }
    ]
    design_traits = [
        {
            "trait": "eyes",
            "description_ru": "Серые глаза",
            "description_en": "Grey eyes",
            "assumption_ru": "нейтральное допущение",
        },
        {
            "trait": "hair",
            "description_ru": "Тёмные волосы средней длины",
            "description_en": "Medium-length dark hair",
            "assumption_ru": "нейтральное допущение",
        },
    ]
    kept_explicit, kept_design = resolve_appearance_with_design_fallback(
        explicit_facts, design_traits
    )
    assert len(kept_explicit) == 1
    assert kept_explicit[0]["description_en"] == "Bright green eyes"
    # Design trait for "eyes" is suppressed because explicit fact covers eyes; "hair" is retained.
    assert [t["trait"] for t in kept_design] == ["hair"]


def test_build_bounded_design_input_isolates_permanent_facts_and_flags_non_permanent_only() -> None:
    policy = IllustrationPolicy()
    sizer = _real_sizer()
    entity = {"entity_id": "ent-hero", "canonical_name": "Hero", "entity_kind": "person"}
    perm_fact = {
        "fact_id": "f-perm",
        "temporal_scope": "permanent",
        "position_key": format_position_key(0, 0, 0),
        "description_ru": "Шрам на лбу",
        "description_en": "Scar on forehead",
    }
    state_fact = {
        "fact_id": "f-state",
        "temporal_scope": "state_change",
        "position_key": format_position_key(0, 1, 0),
        "description_ru": "Младенец в одеяле",
        "description_en": "Infant wrapped in a blanket",
    }
    epi_fact = {
        "fact_id": "f-epi",
        "temporal_scope": "episodic",
        "position_key": format_position_key(0, 2, 0),
        "description_ru": "Спит на крыльце",
        "description_en": "Sleeping on the doorstep",
    }

    # Permanent facts exist -> ONLY permanent facts sent; non_permanent_context_only is False.
    with_perm = _build_bounded_design_input(
        entity=entity,
        facts=[perm_fact, state_fact, epi_fact],
        sizer=sizer,
        book_id="b1",
        conditions_id=None,
        policy=policy,
    )
    assert with_perm["non_permanent_context_only"] is False
    assert [f["fact_id"] for f in with_perm["facts"]] == ["f-perm"]
    assert with_perm["omitted_episodic_count"] == 2
    assert with_perm["omitted_fact_count"] == 2

    # No permanent facts -> non_permanent_context_only is True and non-permanent facts are passed.
    only_temp = _build_bounded_design_input(
        entity=entity,
        facts=[epi_fact, state_fact],
        sizer=sizer,
        book_id="b1",
        conditions_id=None,
        policy=policy,
    )
    assert only_temp["non_permanent_context_only"] is True
    assert [f["fact_id"] for f in only_temp["facts"]] == ["f-state", "f-epi"]
    assert [f["temporal_scope"] for f in only_temp["facts"]] == ["state_change", "episodic"]

    # No facts at all -> non_permanent_context_only is False.
    empty_facts = _build_bounded_design_input(
        entity=entity,
        facts=(),
        sizer=sizer,
        book_id="b1",
        conditions_id=None,
        policy=policy,
    )
    assert empty_facts["non_permanent_context_only"] is False
    assert empty_facts["facts"] == []


def test_alias_blocking_singularizes_plural_surnames_and_ignores_generic_kin_place_stopwords() -> None:
    # Plural possessive surname matches singular surname ("John Smith" <-> "the Smiths’ son").
    family_mentions = [
        {"mention_key": "m1", "name": "John Smith", "entity_kind": "person"},
        {"mention_key": "m2", "name": "the Smiths’ son", "entity_kind": "person"},
        {"mention_key": "m3", "name": "the Bakers’ son", "entity_kind": "person"},
    ]
    pairs = build_alias_candidate_pairs(family_mentions)
    assert ("m1", "m2") in pairs
    # Generic "son" MUST NOT pair unrelated families!
    assert ("m2", "m3") not in pairs

    # Generic place nouns ("house") MUST NOT pair unrelated locations.
    place_mentions = [
        {"mention_key": "p1", "name": "Old Stone House", "entity_kind": "location"},
        {"mention_key": "p2", "name": "Tall Brick House", "entity_kind": "location"},
    ]
    assert build_alias_candidate_pairs(place_mentions) == ()

    # Names ending in -ss, -us, -is MUST NOT be truncated to broken stems.
    special_endings = [
        {"mention_key": "s1", "name": "Ross", "entity_kind": "person"},
        {"mention_key": "s2", "name": "Ros", "entity_kind": "person"},
        {"mention_key": "s3", "name": "Marcus", "entity_kind": "person"},
        {"mention_key": "s4", "name": "Marcu", "entity_kind": "person"},
        {"mention_key": "s5", "name": "Iris", "entity_kind": "person"},
        {"mention_key": "s6", "name": "Iri", "entity_kind": "person"},
    ]
    assert build_alias_candidate_pairs(special_endings) == ()


def test_compact_repair_summary_idempotent_stage_preamble_and_utf8_cap() -> None:
    from linguary.application.illustration_context import MAX_REPAIR_SUMMARY_BYTES

    default_msg = compact_repair_summary("не хватает selection_reasons_ru")
    assert "ПОЛНЫЙ JSON-ответ целиком" in default_msg
    assert compact_repair_summary(default_msg) == default_msg
    assert compact_repair_summary(default_msg, stage=IllustrationScopeStage.EXTRACT) == default_msg

    extract_msg = compact_repair_summary(
        "пропущен unit-2", stage=IllustrationScopeStage.EXTRACT
    )
    assert "ВСЕХ переданных source_unit_id в covered_source_unit_ids" in extract_msg
    assert compact_repair_summary(extract_msg, stage=IllustrationScopeStage.EXTRACT) == extract_msg

    cand_msg = compact_repair_summary(
        "пропущен b-1", stage=IllustrationScopeStage.CANDIDATES
    )
    assert "ВСЕХ переданных source_unit_id в covered_source_unit_ids" in cand_msg

    long_msg = compact_repair_summary(
        "Длинная ошибка кириллицей " * 80,
        details=("подробность " * 40,),
        stage=IllustrationScopeStage.EXTRACT,
    )
    assert len(long_msg.encode("utf-8")) <= MAX_REPAIR_SUMMARY_BYTES


def test_choose_canonical_name_three_tiers_and_aliases_in_design_input() -> None:
    from linguary.application.illustration_reference import (
        _choose_canonical_name,
        _score_canonical_name,
    )

    assert _score_canonical_name("Professor McGonagall")[0] == 2
    assert _score_canonical_name("McGonagall")[0] == 2
    assert _score_canonical_name("The Leaky Cauldron")[0] == 2
    assert _score_canonical_name("number four, Privet Drive")[0] == 2
    assert _score_canonical_name("Tabby cat")[0] == 1
    assert _score_canonical_name("tabby cat")[0] == 0
    assert _score_canonical_name("the boy")[0] == 0

    # Tier 2 (2 proper words) > Tier 2 (1 proper word) > Tier 1 > Tier 0
    assert (
        _choose_canonical_name(
            [
                {"name": "tabby cat", "position_key": format_position_key(0, 0, 0)},
                {"name": "Tabby cat", "position_key": format_position_key(0, 1, 0)},
                {"name": "McGonagall", "position_key": format_position_key(0, 2, 0)},
                {"name": "Professor McGonagall", "position_key": format_position_key(0, 3, 0)},
            ]
        )
        == "Professor McGonagall"
    )
    assert (
        _choose_canonical_name(
            [
                {"name": "tabby cat", "position_key": format_position_key(0, 0, 0)},
                {"name": "McGonagall", "position_key": format_position_key(0, 2, 0)},
            ]
        )
        == "McGonagall"
    )
    assert (
        _choose_canonical_name(
            [
                {"name": "tabby cat", "position_key": format_position_key(0, 0, 0)},
                {"name": "Tabby cat", "position_key": format_position_key(0, 1, 0)},
            ]
        )
        == "Tabby cat"
    )
    assert (
        _choose_canonical_name(
            [
                {"name": "a dark cupboard", "position_key": format_position_key(0, 0, 0)},
                {"name": "number four, Privet Drive", "position_key": format_position_key(0, 1, 0)},
            ]
        )
        == "number four, Privet Drive"
    )
    assert (
        _choose_canonical_name(
            [
                {"name": "the pub", "position_key": format_position_key(0, 0, 0)},
                {"name": "The Leaky Cauldron", "position_key": format_position_key(0, 1, 0)},
            ]
        )
        == "The Leaky Cauldron"
    )

    # _build_bounded_design_input includes up to 8 aliases
    bounded = _build_bounded_design_input(
        entity={
            "entity_id": "ent-1",
            "canonical_name": "Professor McGonagall",
            "aliases": [f"alias-{i}" for i in range(12)],
            "entity_kind": "person",
        },
        facts=(),
        sizer=_real_sizer(),
        book_id="b1",
        conditions_id=None,
        policy=IllustrationPolicy(),
    )
    assert bounded["aliases"] == [f"alias-{i}" for i in range(8)]


async def test_entity_persists_canonical_name_alias_first_positions_and_section_orders(
    tmp_path: Path,
) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            covered = []
            for u in data["units"]:
                covered.append(u["source_unit_id"])
                for blk in u["blocks"]:
                    if "tabby cat" in blk["text"]:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                mention_id=f"m-{blk['block_id']}",
                                name="tabby cat",
                                entity_kind="person",
                                alias_of_hint="Professor McGonagall",
                                evidence=_evidence(blk, "tabby cat"),
                                form=None,
                            )
                        )
                    elif "Professor McGonagall" in blk["text"]:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                mention_id=f"m-{blk['block_id']}",
                                name="Professor McGonagall",
                                entity_kind="person",
                                alias_of_hint=None,
                                evidence=_evidence(blk, "Professor McGonagall"),
                                form=None,
                            )
                        )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions),
                facts=(),
                covered_source_unit_ids=tuple(covered),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict="same_entity", evidence_fact_ids=()
                    )
                    for p in data["pairs"]
                )
            )
        raise AssertionError(req.kind)

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-0", "Ch 1", [("b-0", "A tabby cat sat on the brick wall.")]),
            ("sec-1", "Ch 2", [("b-1", "Professor McGonagall stepped forward.")]),
        ],
        handler=_handler,
        book_id="book-canon-meta",
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    with harness.uow.transaction() as tx:
        entities, total = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.ENTITY
        )
        assert total == 1
        pay = entities[0].raw_payload()
        assert pay["canonical_name"] == "Professor McGonagall"
        assert pay["aliases"] == ["tabby cat"]
        assert set(pay["alias_first_positions"].keys()) == {"tabby cat", "Professor McGonagall"}
        assert pay["alias_first_positions"]["tabby cat"] < pay["alias_first_positions"]["Professor McGonagall"]
        assert pay["section_orders"] == [0, 1]


def test_validate_design_strips_trait_prefix_before_checks_and_rejects_empty() -> None:
    from datetime import UTC, datetime

    from linguary.domain.illustrations import IllustrationScope

    ref = IllustrationReference.__new__(IllustrationReference)
    now = datetime(2026, 11, 26, tzinfo=UTC)
    design_scope = IllustrationScope(
        id="sc-des-pref",
        generation_id="gen-1",
        parent_scope_id=None,
        stage=IllustrationScopeStage.DESIGN,
        scope_key="design:ent-1",
        section_id=None,
        section_order=None,
        section_title=None,
        task_id=None,
        input_sha256="a" * 64,
        state=IllustrationScopeState.RUNNING,
        reason_code=None,
        attempt_id=None,
        output_sha256=None,
        payload=None,
        summary={"entity_id": "ent-1", "entity_kind": "person", "style": "monochrome_ink"},
        created_at=now,
        updated_at=now,
    )

    ok_res = ref._validate_design(
        design_scope,
        IllustrationDesignResponse(
            entity_id="ent-1",
            traits=(
                IllustrationDesignTraitDTO(
                    trait="palette_value",
                    description_ru="palette_value: Контрастная тушь",
                    description_en="Palette_Value: high-contrast black ink",
                    assumption_ru="",
                ),
            ),
        ),
    )
    assert ok_res.ok is True and ok_res.payload is not None
    assert ok_res.payload["traits"][0]["description_en"] == "high-contrast black ink"
    assert ok_res.payload["traits"][0]["description_ru"] == "Контрастная тушь"

    empty_after_strip = ref._validate_design(
        design_scope,
        IllustrationDesignResponse(
            entity_id="ent-1",
            traits=(
                IllustrationDesignTraitDTO(
                    trait="palette_value",
                    description_ru="Контрастная тушь",
                    description_en="palette_value:   ",
                    assumption_ru="",
                ),
            ),
        ),
    )
    assert empty_after_strip.ok is False

    color_after_strip = ref._validate_design(
        design_scope,
        IllustrationDesignResponse(
            entity_id="ent-1",
            traits=(
                IllustrationDesignTraitDTO(
                    trait="palette_value",
                    description_ru="Контрастная тушь",
                    description_en="palette_value: vivid green ink",
                    assumption_ru="",
                ),
            ),
        ),
    )
    assert color_after_strip.ok is False
    assert "monochrome_ink" in color_after_strip.repair_reason

    cyr_after_strip = ref._validate_design(
        design_scope,
        IllustrationDesignResponse(
            entity_id="ent-1",
            traits=(
                IllustrationDesignTraitDTO(
                    trait="build",
                    description_ru="Стройный силуэт",
                    description_en="build: Стройный силуэт",
                    assumption_ru="",
                ),
            ),
        ),
    )
    assert cyr_after_strip.ok is False
    assert "кириллиц" in cyr_after_strip.repair_reason


def test_resolve_appearance_state_change_suppresses_anatomical_traits_and_short_token_echo() -> None:
    design = [
        {"trait": "build", "description_en": "Small tabby cat silhouette", "description_ru": "Силуэт кошки"},
        {"trait": "distinctive_mark", "description_en": "Square markings around eyes", "description_ru": "Квадратные отметины"},
        {"trait": "hair", "description_en": "Striped fur", "description_ru": "Полосатая шерсть"},
        {"trait": "eyes", "description_en": "Alert feline gaze", "description_ru": "Настороженный взгляд"},
        {"trait": "age_appearance", "description_en": "Ageless animal", "description_ru": "Взрослая кошка"},
        {"trait": "palette_value", "description_en": "Crisp black ink contrast", "description_ru": "Чёткий контраст туши"},
    ]
    # 1. state_change in explicit_facts suppresses all anatomical traits, preserves palette_value
    _, kept_explicit_sc = resolve_appearance_with_design_fallback(
        [{"temporal_scope": "state_change", "description_en": "Severe woman in a cloak", "description_ru": "Строгая женщина в плаще"}],
        design,
    )
    assert [t["trait"] for t in kept_explicit_sc] == ["palette_value"]

    # 2. state_change in excluded_facts ALSO suppresses all anatomical traits, preserves palette_value
    _, kept_excluded_sc = resolve_appearance_with_design_fallback(
        [{"temporal_scope": "episodic", "description_en": "Standing on the pavement", "description_ru": "Стоит на тротуаре"}],
        design,
        excluded_facts=[
            {"temporal_scope": "state_change", "description_en": "Transformed from a cat", "description_ru": "Превратилась из кошки"}
        ],
    )
    assert [t["trait"] for t in kept_excluded_sc] == ["palette_value"]

    # 3. 3-character lexical echo tokens ("cat", "fur", "tail") suppress matching design trait
    _, kept_short_echo = resolve_appearance_with_design_fallback(
        [],
        [
            {"trait": "attire_default", "description_en": "Cat fur tail collar", "description_ru": "Воротник с мехом кошки"},
            {"trait": "palette_value", "description_en": "Crisp ink linework", "description_ru": "Чёткая линия туши"},
        ],
        excluded_facts=[
            {"temporal_scope": "episodic", "description_en": "Small cat with soft fur and tail", "description_ru": "Кошка с мехом и хвостом"}
        ],
    )
    assert [t["trait"] for t in kept_short_echo] == ["palette_value"]


def test_pack_extract_section_units_respects_scene_block_and_byte_caps() -> None:
    """WP3: _pack_extract_section_units enforces max_units, max_blocks, byte cap, and singleton overflow."""
    from types import SimpleNamespace

    from linguary.application.illustration_reference import _pack_extract_section_units

    class _FakeSizer:
        def measure(self, req: LLMRequest[Any]) -> Any:
            size = len(req.input_text.encode("utf-8"))
            return SimpleNamespace(size_bytes=size)

    def _mk_unit(uid: str, n_blocks: int, text: str = "short") -> dict[str, Any]:
        return {
            "source_unit_id": uid,
            "section_id": "sec-1",
            "scene_id": uid,
            "blocks": [{"block_id": f"{uid}-b{i}", "block_order": i, "text": text} for i in range(n_blocks)],
        }

    def _build(units: Any) -> LLMRequest[Any]:
        return LLMRequest(
            kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
            instructions="test",
            input_text=json.dumps({"units": list(units)}),
        )

    sizer = _FakeSizer()

    # 1. Scene cap = 2, block cap = 16:
    # u1(10 blocks) + u2(10 blocks) = 20 > 16 -> split; u2(10) + u3(5) = 15 <= 16 -> packed; u4(18) -> singleton; u5(2)+u6(2)+u7(2) -> (u5,u6), (u7)
    units = [
        _mk_unit("u1", 10),
        _mk_unit("u2", 10),
        _mk_unit("u3", 5),
        _mk_unit("u4", 18),
        _mk_unit("u5", 2),
        _mk_unit("u6", 2),
        _mk_unit("u7", 2),
    ]
    pages = _pack_extract_section_units(
        units,
        build_request=_build,
        sizer=sizer,  # type: ignore[arg-type]
        target_bytes=12_288,
        max_units=2,
        max_blocks=16,
    )
    assert [[u["source_unit_id"] for u in p] for p in pages] == [
        ["u1"],
        ["u2", "u3"],
        ["u4"],
        ["u5", "u6"],
        ["u7"],
    ]

    # 2. Byte cap splits even when unit/block caps allow packing.
    big_units = [_mk_unit("b1", 1, "x" * 7000), _mk_unit("b2", 1, "y" * 7000)]
    byte_pages = _pack_extract_section_units(
        big_units,
        build_request=_build,
        sizer=sizer,  # type: ignore[arg-type]
        target_bytes=12_288,
        max_units=2,
        max_blocks=16,
    )
    assert [[u["source_unit_id"] for u in p] for p in byte_pages] == [["b1"], ["b2"]]


async def test_plan_scopes_packs_extract_strictly_per_section(tmp_path: Path) -> None:
    """WP3: EXTRACT scopes never span multiple chapters/sections; each has concrete section_id."""
    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-1", "Ch 1", [("b-1", "Alice walked down the lane.")]),
            ("sec-2", "Ch 2", [("b-2", "Bob waited by the gate.")]),
        ],
        handler=lambda _req, _n: None,
    )
    _ref, gen_id = _create_and_plan(harness)
    with harness.uow.read_transaction() as tx:
        scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
    assert [s.scope_key for s in scopes] == ["extract:p0000", "extract:p0001"]
    assert [s.section_id for s in scopes] == ["sec-1", "sec-2"]


@pytest.mark.parametrize(
    ("target", "problem"),
    [(target, problem) for target in ("mention", "action", "participant")
     for problem in ("missing-quote", "ambiguous-quote", "missing-text", "index")]
    + [("form", "index"), ("fact", "index"), ("mixed", "index"),
       ("mixed", "long-index"), ("action", "long-index")],
)
async def test_v2_text_evidence_reports_the_problem_and_repairs_the_same_scope(
    tmp_path: Path, target: str, problem: str,
) -> None:
    book_text = "Mira opened the door. Then Mira waved. She waved again. The tall woman had dark hair."
    quote = "Then Mira waved."
    extract_kind = LLMResponseKind.ILLUSTRATION_EXTRACT
    candidates_kind = LLMResponseKind.ILLUSTRATION_CANDIDATES
    extract_target = target in {"mention", "form", "fact"}
    target_kind = extract_kind if extract_target else candidates_kind
    event_id = "e4-" + "я" * 180 if target == "mixed" else "e4"
    long_index = "1234567890" * (24 if target == "mixed" else 100)

    def handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)

        def evidence(field: str, excerpt: str, *, within: str = quote) -> TextEvidenceDTO:
            valid = TextEvidenceDTO(block["block_id"], within, excerpt, 1)
            if field != target or req.repair_turns:
                return valid
            match problem:
                case "missing-quote":
                    return replace(valid, quote="Mira danced.")
                case "ambiguous-quote":
                    return replace(valid, quote="Mira")
                case "missing-text":
                    return replace(valid, evidence_text="opened")
                case "long-index":
                    return replace(valid, quote=book_text, evidence_occurrence=int(long_index))
                case "index" if field == "action":
                    return replace(valid, quote=book_text, evidence_occurrence=3)
                case "index":
                    return replace(valid, evidence_occurrence=2)
            raise AssertionError(problem)

        if req.kind is extract_kind:
            unit, = data["units"]
            block, = unit["blocks"]
            description = "The tall woman had dark hair."
            form = IllustrationFormEvidenceDTO(
                "human", "woman", "adult", evidence("form", "tall woman", within=description),
            ) if target == "form" else None
            facts = (IllustrationFactV2DTO(
                "f1", "m1", "permanent", "Тёмные волосы", "Dark hair", ("hair",), "set",
                evidence("fact", "dark hair", within=description),
            ),) if target == "fact" else ()
            mention = IllustrationMentionV2DTO("m1", "Mira", "person", None, evidence("mention", "Mira"), form)
            return IllustrationExtractV2Response((mention,), facts, (unit["source_unit_id"],), True)
        if req.kind is candidates_kind:
            block, = data["blocks"]
            event = IllustrationCandidateEventV2DTO(
                event_id, "Взмах рукой", "Мира машет рукой", "Приветствие", "action", evidence("action", "waved"),
                (evidence("mixed" if target == "mixed" else "participant", "Mira"),), (), block["block_id"],
            )
            events = (event,)
            if target == "mixed":
                valid = replace(event, event_id="e1", title_ru="Приветствие", participants=(evidence("participant", "Mira"),))
                events = (valid, event)
            payload = IllustrationCandidatesV2Response(data["scene_id"], events, None, (block["source_unit_id"],), True)
            return parse_payload(req.kind, json.dumps(asdict(payload)), contract_version=req.contract_version)
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse((cid,), (IllustrationSelectionReasonDTO(cid, "Приветствие"),))
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response("Subject 1 waves", "In the foreground", "Indoors", "Eye level", "Soft shadows")
        raise AssertionError(req.kind)

    harness = _seed_book_with_narrative(
        tmp_path, sections_blocks=[("sec-1", "Chapter 1", [("b-1", book_text)])], handler=handler,
    )
    chapter = IllustrationChapter(harness.uow, source=harness.source, runtime=harness.runtime)
    ref, generation_id = _create_and_plan(harness, chapter=chapter)
    await _drain_ref_tasks(harness, ref, chapter=chapter)

    stage = IllustrationScopeStage.EXTRACT if extract_target else IllustrationScopeStage.CANDIDATES
    requests = [r for r in harness.client.requests if r.kind is target_kind]
    with harness.uow.read_transaction() as tx:
        scope, = tx.illustrations.list_scopes(generation_id, stage=stage)
        extract, = tx.illustrations.list_scopes(generation_id, stage=IllustrationScopeStage.EXTRACT)
        gen = tx.illustrations.get_generation(harness.book_id, generation_id)
    assert scope.state is IllustrationScopeState.ACCEPTED and scope.payload is not None
    assert scope.parent_scope_id is None
    assert gen is not None and gen.calls_reserved == 0
    assert extract.payload is not None
    mention, = extract.payload["mentions"]
    assert (mention["char_start"], mention["char_end"], mention["quote"]) == (27, 31, "Mira")
    if not extract_target:
        card, = scope.payload["cards"]
        anchor, = card["anchors"]
        assert (anchor["start"], anchor["end"], anchor["quote"]) == (32, 37, "waved")
        assert tuple(card["participant_names"]) == ("Mira",)
    if target == "mixed":
        initial, = requests
        dropped, = scope.payload["dropped_events"]
        assert card["title_ru"] == "Приветствие"
        assert dropped["event_id"] == event_id
        assert dropped["reason_code"] == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
        detail = dropped["detail"]
        assert len(detail.encode("utf-8")) <= 256 and detail.endswith("...")
    else:
        initial, repair = requests
        assert repair.scope_id == scope.id
        assert repair.input_text == initial.input_text
        _, detail = repair.repair_turns[0]
    assert initial.scope_id == scope.id and not initial.repair_turns
    assert initial.contract_version == 2
    assert all(_real_sizer().measure(r).size_bytes <= (40_960 if r.repair_turns else 39_760) for r in requests)
    expected_label = {
        "mention": "Упоминание m1", "form": "Облик упоминания m1", "fact": "Факт f1",
        "action": "Действие события e4", "participant": "Участник события e4", "mixed": "Участник события e4",
    }[target]
    if problem == "long-index":
        assert "Внутри quote допустимы индексы от 1 до 2." in detail
        requested = detail.split("evidence_occurrence=", 1)[1].split(" Внутри quote", 1)[0]
        assert requested.endswith("…") and len(requested) > 1 and long_index.startswith(requested[:-1])
    elif problem == "index":
        field, bounds = (
            ("evidence_occurrence=3", "допустимы индексы от 1 до 2")
            if target == "action" else ("evidence_occurrence=2", "допустим индекс 1")
        )
        assert f"{field}. Внутри quote {bounds}." in detail
        assert detail.index(field) < detail.index(expected_label)
    else:
        assert {
            "missing-quote": "quote не найдена в блоке",
            "ambiguous-quote": "quote повторяется в блоке",
            "missing-text": "evidence_text не найден внутри quote",
        }[problem] in detail
    assert expected_label in detail
    assert "unique excerpt from visible block_id text" in initial.instructions
    assert "evidence_text: from quote" in initial.instructions
    assert "evidence_occurrence: its 1-based match number in quote" in initial.instructions
    assert 'Mira opened the door. Then Mira waved.' in initial.instructions
    assert 'quote="Then Mira waved."' in initial.instructions
    assert 'evidence_text="Mira"' in initial.instructions
    assert 'evidence_occurrence=1' in initial.instructions


async def test_composite_extract_auto_splits_after_validation_repairs_exhausted(
    tmp_path: Path,
) -> None:
    """WP3: composite EXTRACT scope auto-splits after exhausting max_repair_turns on validation errors."""
    seen_unit_counts: list[int] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            units = data["units"]
            total_blocks = sum(len(u["blocks"]) for u in units)
            seen_unit_counts.append(total_blocks)
            if total_blocks > 1:
                # Emit unknown subject_mention_id on composite packet so all repair turns fail.
                first_blk = units[0]["blocks"][0]
                return IllustrationExtractV2Response(
                    mentions=(),
                    facts=(
                        IllustrationFactV2DTO(
                            fact_id="f-bad",
                            subject_mention_id="missing-mention",
                            temporal_scope="permanent",
                            description_ru="Описание",
                            description_en="Description",
                            slots=("face",),
                            operation="set",
                            evidence=_evidence(first_blk, first_blk["text"][:10]),
                        ),
                    ),
                    covered_source_unit_ids=tuple(u["source_unit_id"] for u in units),
                    complete=True,
                )
            blk = units[0]["blocks"][0]
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        mention_id="m1",
                        name="Alice",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(blk, "Alice"),
                        form=None,
                    ),
                ),
                facts=(),
                covered_source_unit_ids=(units[0]["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict="same_entity", evidence_fact_ids=()
                    )
                    for p in data.get("pairs", ())
                )
            )
        raise AssertionError(f"unexpected {req.kind}")

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            (
                "sec-1",
                "Ch 1",
                [
                    ("b-1", "Alice stood at the wooden door."),
                    ("b-2", "Alice looked across the garden."),
                ],
            )
        ],
        handler=_handler,
        policy=IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=3),
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        extract_scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
    assert gen is not None and gen.registry_sha256 is not None
    # Parent scope split into 2 single-block children (#L/#R) and both succeeded!
    states_by_key = {s.scope_key: s.state for s in extract_scopes}
    assert states_by_key["extract:p0000"] is IllustrationScopeState.SPLIT
    assert states_by_key["extract:p0000.d1.0"] is IllustrationScopeState.ACCEPTED
    assert states_by_key["extract:p0000.d1.1"] is IllustrationScopeState.ACCEPTED
    # Parent attempted initial + 1 repair (2 calls with 2 blocks), then children ran with 1 block each.
    assert seen_unit_counts == [2, 2, 1, 1]
    # Repair prompt after unknown subject_mention_id explicitly instructs using mentions from the same response.
    repair_req = harness.client.requests[1]
    assert any(
        "укажи mention_id из массива mentions этого же ответа" in instr
        for instr in repair_req.repair_instructions
    )


async def test_composite_extract_auto_splits_after_format_error_repairs_exhausted(
    tmp_path: Path,
) -> None:
    """WP3: composite EXTRACT scope auto-splits after exhausting max_repair_turns on LLMResponseFormatError."""
    from linguary.application.ports.llm import LLMResponseFormatError

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            units = data["units"]
            total_blocks = sum(len(u["blocks"]) for u in units)
            if total_blocks > 1:
                raise LLMResponseFormatError("invalid json schema")
            blk = units[0]["blocks"][0]
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        mention_id="m1",
                        name="Alice",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(blk, "Alice"),
                        form=None,
                    ),
                ),
                facts=(),
                covered_source_unit_ids=(units[0]["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict="same_entity", evidence_fact_ids=()
                    )
                    for p in data.get("pairs", ())
                )
            )
        raise AssertionError(f"unexpected {req.kind}")

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            (
                "sec-1",
                "Ch 1",
                [
                    ("b-1", "Alice opened the iron gate."),
                    ("b-2", "Alice stepped onto the path."),
                ],
            )
        ],
        handler=_handler,
        policy=IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=3),
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        extract_scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
    assert gen is not None and gen.registry_sha256 is not None
    states_by_key = {s.scope_key: s.state for s in extract_scopes}
    assert states_by_key["extract:p0000"] is IllustrationScopeState.SPLIT
    assert states_by_key["extract:p0000.d1.0"] is IllustrationScopeState.ACCEPTED
    assert states_by_key["extract:p0000.d1.1"] is IllustrationScopeState.ACCEPTED


async def test_composite_extract_respects_max_split_depth_on_repeated_validation_error(
    tmp_path: Path,
) -> None:
    """WP3: auto-split stops cleanly with SPLIT_DEPTH_EXHAUSTED once max_split_depth is reached."""
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        units = data["units"]
        first_blk = units[0]["blocks"][0]
        return IllustrationExtractV2Response(
            mentions=(),
            facts=(
                IllustrationFactV2DTO(
                    fact_id="f-bad",
                    subject_mention_id="missing-mention",
                    temporal_scope="permanent",
                    description_ru="Описание",
                    description_en="Description",
                    slots=("face",),
                    operation="set",
                    evidence=_evidence(first_blk, first_blk["text"][:10]),
                ),
            ),
            covered_source_unit_ids=tuple(u["source_unit_id"] for u in units),
            complete=True,
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            (
                "sec-1",
                "Ch 1",
                [
                    ("b-1", "Alice opened the wooden door."),
                    ("b-2", "Alice walked into the hall."),
                    ("b-3", "Alice looked up the stairs."),
                    ("b-4", "Alice heard a soft whisper."),
                ],
            )
        ],
        handler=_handler,
        policy=IllustrationPolicy(max_repair_turns=0, max_split_depth=1),
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    with harness.uow.read_transaction() as tx:
        scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
    by_key = {s.scope_key: s for s in scopes}
    assert by_key["extract:p0000"].state is IllustrationScopeState.SPLIT
    assert by_key["extract:p0000.d1.0"].state is IllustrationScopeState.FAILED
    assert by_key["extract:p0000.d1.0"].reason_code == IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value
    assert by_key["extract:p0000.d1.1"].state is IllustrationScopeState.FAILED
    assert by_key["extract:p0000.d1.1"].reason_code == IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value


def test_resolve_verdict_graph_clusters_clique_single_diff_and_order_independent() -> None:
    import random

    # 9-clique with 35 same_edges and 1 diff_edge(n7, n8) -> preserves 7 nodes in one cluster!
    nodes_k9 = [f"n{i}" for i in range(9)]
    diff_k9 = [("n7", "n8")]
    same_k9 = [
        (nodes_k9[i], nodes_k9[j])
        for i in range(9)
        for j in range(i + 1, 9)
        if not (nodes_k9[i] == "n7" and nodes_k9[j] == "n8")
    ]
    assert len(same_k9) == 35

    rng = random.Random(42)
    expected_k9 = (tuple(f"n{i}" for i in range(7)), ("n7",), ("n8",))
    for _ in range(20):
        same_perm = list(same_k9)
        diff_perm = list(diff_k9)
        rng.shuffle(same_perm)
        rng.shuffle(diff_perm)
        same_perm = [(v, u) if rng.random() < 0.5 else (u, v) for u, v in same_perm]
        clusters = resolve_verdict_graph_clusters(
            nodes_k9, same_edges=same_perm, diff_edges=diff_perm
        )
        assert clusters == expected_k9
        for comp in clusters:
            assert not ("n7" in comp and "n8" in comp)

    # {A1..A3}-X-{B1,B2} with diff(A1, B1) -> 3 clusters: (A1,A2,A3), (B1,B2), (X,)
    nodes_bridge = ["A1", "A2", "A3", "X", "B1", "B2"]
    same_bridge = [
        ("A1", "A2"),
        ("A2", "A3"),
        ("A1", "A3"),
        ("A1", "X"),
        ("X", "B1"),
        ("B1", "B2"),
    ]
    diff_bridge = [("A1", "B1")]
    expected_bridge = (("A1", "A2", "A3"), ("B1", "B2"), ("X",))
    for _ in range(20):
        same_perm = list(same_bridge)
        rng.shuffle(same_perm)
        clusters = resolve_verdict_graph_clusters(
            nodes_bridge, same_edges=same_perm, diff_edges=diff_bridge
        )
        assert clusters == expected_bridge


def test_build_alias_candidate_pairs_anonymous_context_blocking() -> None:
    # Anonymous "the boy" in section 0 with valid position_key pairs with <= 8 nearest person neighbors.
    mentions: list[dict[str, Any]] = [
        {
            "mention_key": "m-anon",
            "name": "the boy",
            "entity_kind": "person",
            "position_key": format_position_key(0, 10, 0),
        },
        # Location in same section must NOT be paired with person.
        {
            "mention_key": "m-loc",
            "name": "Everlost",
            "entity_kind": "location",
            "position_key": format_position_key(0, 10, 5),
        },
        # Person in another section must NOT be paired via context blocking.
        {
            "mention_key": "m-other-sec",
            "name": "OtherChapterHero",
            "entity_kind": "person",
            "position_key": format_position_key(1, 10, 0),
        },
    ]
    # 10 named persons in section 0 at varying distances from block 10.
    for idx in range(10):
        mentions.append(
            {
                "mention_key": f"m-named-{idx:02d}",
                "name": f"Hero{idx}",
                "entity_kind": "person",
                "position_key": format_position_key(0, 10 + idx + 1, 0),
            }
        )

    pairs = build_alias_candidate_pairs(mentions)
    anon_neighbors = {
        b if a == "m-anon" else a
        for a, b in pairs
        if "m-anon" in (a, b)
    }
    assert len(anon_neighbors) == 8
    assert anon_neighbors == {f"m-named-{idx:02d}" for idx in range(8)}
    assert "m-loc" not in anon_neighbors
    assert "m-other-sec" not in anon_neighbors

    # Mentions WITHOUT valid position_key MUST NOT be linked by contextual blocking.
    no_pos = [
        {"mention_key": "m1", "name": "the boy", "entity_kind": "person"},
        {"mention_key": "m2", "name": "Nick", "entity_kind": "person"},
        {"mention_key": "m3", "name": "the girl", "entity_kind": "person", "position_key": "bad"},
        {"mention_key": "m4", "name": "Allie", "entity_kind": "person", "position_key": format_position_key(0, 1, 0)},
    ]
    assert build_alias_candidate_pairs(no_pos) == ()

    # Descriptors containing proper names ("the Smiths’ son" vs "the Bakers’ son") MUST NOT link even with position_key.
    family_with_pos = [
        {
            "mention_key": "f1",
            "name": "the Smiths’ son",
            "entity_kind": "person",
            "position_key": format_position_key(0, 1, 0),
        },
        {
            "mention_key": "f2",
            "name": "the Bakers’ son",
            "entity_kind": "person",
            "position_key": format_position_key(0, 2, 0),
        },
    ]
    assert build_alias_candidate_pairs(family_with_pos) == ()


def test_choose_canonical_name_glossary_and_frequency_priority() -> None:
    from linguary.application.illustration_reference import _choose_canonical_name
    from linguary.domain import glossary_key

    # Frequent glossary name Nick beats rare multi-word nickname Chocolate Boy.
    members = [
        {"name": "Chocolate Boy", "position_key": format_position_key(0, 1, 0)},
        *[
            {"name": "Nick", "position_key": format_position_key(0, 2 + i, 0)}
            for i in range(8)
        ],
    ]
    assert (
        _choose_canonical_name(
            members,
            glossary_source_keys=frozenset({glossary_key("Nick")}),
        )
        == "Nick"
    )
    # Even without glossary, frequency (8 vs 1) beats rare multi-word nickname.
    assert _choose_canonical_name(members) == "Nick"

    # At equal count (1 vs 1), glossary membership wins.
    equal_members = [
        {"name": "Chocolate Boy", "position_key": format_position_key(0, 1, 0)},
        {"name": "Nick", "position_key": format_position_key(0, 2, 0)},
    ]
    assert (
        _choose_canonical_name(
            equal_members,
            glossary_source_keys=frozenset({glossary_key("Nick")}),
        )
        == "Nick"
    )

    # At equal count and equal glossary status, more complete name still wins (Professor McGonagall > McGonagall).
    assert (
        _choose_canonical_name(
            [
                {"name": "McGonagall", "position_key": format_position_key(0, 1, 0)},
                {"name": "Professor McGonagall", "position_key": format_position_key(0, 2, 0)},
            ]
        )
        == "Professor McGonagall"
    )


def test_display_name_preserves_canonical_once_revealed() -> None:
    from linguary.application.illustration_reference import _display_name_at_position

    entity = {
        "entity_id": "ent-nick",
        "entity_kind": "person",
        "canonical_name": "Nick",
        "aliases": ["the boy", "Chocolate Boy"],
        "alias_first_positions": {
            "the boy": format_position_key(0, 0, 0),
            "Nick": format_position_key(1, 0, 0),
            "Chocolate Boy": format_position_key(1, 38, 0),
        },
    }
    # Before Nick is revealed (ch 0), spoiler-free display stays "the boy".
    assert _display_name_at_position(entity, format_position_key(0, 5, 0)) == "the boy"
    # Once Nick is revealed (ch 1 and ch 4 / order 3), canonical_name "Nick" is preserved (never reverts to "Chocolate Boy").
    assert _display_name_at_position(entity, format_position_key(1, 5, 0)) == "Nick"
    assert _display_name_at_position(entity, format_position_key(3, 5, 0)) == "Nick"


async def test_entity_persists_glossary_translations_and_design_stays_anonymous(
    tmp_path: Path,
) -> None:
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    design_inputs: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            unit, = data["units"]
            block, = unit["blocks"]
            form = IllustrationFormEvidenceDTO(
                "human", "boy", "child", _evidence(block, "a boy with chocolate around his mouth"),
            )
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", "Nick", "person", None, _evidence(block, "Nick"), form),
                    IllustrationMentionV2DTO("m2", "Nick", "person", None, _evidence(block, "Nick", 2), None),
                ),
                facts=(IllustrationFactV2DTO(
                    "f1", "m1", "permanent", "Шоколад вокруг рта", "Chocolate around the mouth",
                    ("face",), "set", _evidence(block, "chocolate around his mouth"),
                ),),
                covered_source_unit_ids=(unit["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        design_inputs.append(data)
        assert all(term not in req.input_text for term in ("Nick", "Everlost", "Ник", "Эверлост", "Future Villain"))
        fact, = data["facts"]
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("face",), fact["description_en"], "source_fact", (fact["fact_id"],), None),),
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-1", "Ch 1", [("b-1", "Nick, a boy with chocolate around his mouth, stood in Everlost. Nick waved.")])
        ],
        handler=_handler,
    )
    with harness.uow.transaction() as tx:
        tx.glossary.save(
            TermConcept(
                id="c-nick",
                book_id=harness.book_id,
                type=ConceptType.PERSON,
                canonical_source_text="Nick",
                status=TermStatus.APPROVED,
                variants=(
                    TermVariant(
                        concept_id="c-nick",
                        language="ru",
                        text="Ник",
                        status=TermStatus.APPROVED,
                    ),
                ),
            )
        )
        tx.glossary.save(
            TermConcept(
                id="c-everlost",
                book_id=harness.book_id,
                type=ConceptType.PLACE,
                canonical_source_text="Everlost",
                status=TermStatus.APPROVED,
                variants=(
                    TermVariant(
                        concept_id="c-everlost",
                        language="ru",
                        text="Эверлост",
                        status=TermStatus.APPROVED,
                    ),
                ),
            )
        )
        tx.glossary.save(
            TermConcept(
                id="c-future",
                book_id=harness.book_id,
                type=ConceptType.PERSON,
                canonical_source_text="Future Villain",
                status=TermStatus.APPROVED,
                variants=(
                    TermVariant(
                        concept_id="c-future",
                        language="ru",
                        text="Будущий злодей",
                        status=TermStatus.APPROVED,
                    ),
                ),
            )
        )

    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.ENTITY
        )
    assert len(entities) == 1
    ent_pay = entities[0].raw_payload()
    assert ent_pay["canonical_name"] == "Nick"
    assert ent_pay["glossary_translation_ru"] == "Ник"
    assert ent_pay["alias_translations_ru"] == {"Nick": "Ник"}

    assert len(design_inputs) == 1
    assert "glossary_terms_ru" not in design_inputs[0]

    # Legacy design packets still truncate glossary context to their wire budget.
    sizer = _real_sizer()
    legacy_policy = IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION)
    base_req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_DESIGN,
        stage=IllustrationScopeStage.DESIGN,
        input_payload=_build_bounded_design_input(
            entity=ent_pay,
            facts=(),
            sizer=sizer,
            book_id=harness.book_id,
            conditions_id=None,
            policy=legacy_policy,
        ),
        book_id=harness.book_id,
        conditions_id=None,
        policy=legacy_policy,
    )
    tight_budget = sizer.measure(base_req).size_bytes + 80
    many_terms = {f"Term{i:02d}": f"Термин{i:02d}" for i in range(30)}
    tight_policy = IllustrationPolicy(
        policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION,
        max_request_bytes=tight_budget + REPAIR_RESERVE_BYTES,
        repair_reserve_bytes=REPAIR_RESERVE_BYTES,
    )
    bounded_tight = _build_bounded_design_input(
        entity=ent_pay,
        facts=(),
        sizer=sizer,
        book_id=harness.book_id,
        conditions_id=None,
        policy=tight_policy,
        glossary_terms_ru=many_terms,
    )
    bounded_req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_DESIGN,
        stage=IllustrationScopeStage.DESIGN,
        input_payload=bounded_tight,
        book_id=harness.book_id,
        conditions_id=None,
        policy=tight_policy,
    )
    assert sizer.measure(bounded_req).size_bytes <= tight_budget
    assert len(bounded_tight.get("glossary_terms_ru", {})) < len(many_terms)


async def test_design_truncated_retry_recovers_and_exhaustion_fails_cleanly(
    tmp_path: Path,
) -> None:
    from linguary.application.ports.llm import LLMResponseFormatError

    # Case 1: DESIGN truncates on attempt 1, succeeds on attempt 2 with repair turn!
    design_calls = 0
    seen_design_repairs: list[tuple[tuple[str | None, str], ...]] = []

    def _extract(data: dict[str, Any]) -> IllustrationExtractV2Response:
        unit, = data["units"]
        block, = unit["blocks"]
        return IllustrationExtractV2Response(
            mentions=(
                IllustrationMentionV2DTO(
                    "m1", "Alice", "person", None, _evidence(block, "Alice"),
                    IllustrationFormEvidenceDTO("human", "woman", "adult", _evidence(block, "a woman")),
                ),
                IllustrationMentionV2DTO("m2", "Alice", "person", None, _evidence(block, "Alice", 2), None),
            ),
            facts=(),
            covered_source_unit_ids=(unit["source_unit_id"],),
            complete=True,
        )

    def _handler_recover(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal design_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            return _extract(data)
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        design_calls += 1
        seen_design_repairs.append(req.repair_turns)
        if design_calls == 1:
            raise LLMResponseFormatError("truncated", truncated=True)
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("silhouette",), "Crisp ink silhouette", "design_assumption", (), "Деталь силуэта"),),
        )

    h1 = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Ch 1", [("b-1", "Alice, a woman, stood. Alice waited.")])],
        handler=_handler_recover,
        book_id="book-design-trunc-ok",
        policy=IllustrationPolicy(max_calls_per_scope_activation=3),
    )
    ref1, gen1 = _create_and_plan(h1)
    await _drain_ref_tasks(h1, ref1)

    assert design_calls == 2
    assert seen_design_repairs[0] == ()
    assert seen_design_repairs[1]
    assert "обрезан по длине" in seen_design_repairs[1][0][1]
    with h1.uow.read_transaction() as tx:
        d_scopes = tx.illustrations.list_scopes(gen1, stage=IllustrationScopeStage.DESIGN)
        assert len(d_scopes) == 1 and d_scopes[0].state is IllustrationScopeState.ACCEPTED

    # Case 2: DESIGN always truncates -> stops at max_calls_per_scope_activation and fails PROVIDER_TRUNCATED.
    always_calls = 0

    def _handler_always_trunc(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal always_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            return _extract(data)
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        always_calls += 1
        raise LLMResponseFormatError("truncated again", truncated=True)

    h2 = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-1", "Ch 1", [("b-1", "Alice, a woman, stood. Alice waited.")])],
        handler=_handler_always_trunc,
        book_id="book-design-trunc-fail",
        policy=IllustrationPolicy(max_calls_per_scope_activation=2),
    )
    ref2, gen2 = _create_and_plan(h2)
    await _drain_ref_tasks(h2, ref2)

    assert always_calls == 2
    with h2.uow.read_transaction() as tx:
        d_scopes2 = tx.illustrations.list_scopes(gen2, stage=IllustrationScopeStage.DESIGN)
        assert len(d_scopes2) == 1
        assert d_scopes2[0].state is IllustrationScopeState.FAILED
        assert d_scopes2[0].reason_code == IllustrationReasonCode.PROVIDER_TRUNCATED.value


async def test_wire_id_aliases_extract_long_and_short_ids_and_repair_rewrite(
    tmp_path: Path,
) -> None:
    from linguary.application.illustration_context import (
        decode_wire_id_aliases,
        encode_wire_id_aliases,
        rewrite_repair_ids_to_wire,
    )

    uuid_b1 = "11111111-2222-4333-8444-555555555555"
    long_scene = "a" * 64
    long_unit = f"sec-uuid:scene:{long_scene}"
    raw_input = {
        "units": [
            {
                "source_unit_id": long_unit,
                "section_id": "sec-1",
                "scene_id": long_scene,
                "blocks": [
                    {"block_id": uuid_b1, "block_order": 0, "text": "Alice stood tall."},
                    {"block_id": "b-0", "block_order": 1, "text": "Short block id."},
                    {"block_id": "b-atomic", "block_order": 2, "text": "Atomic id."},
                    {"block_id": "sec0-b0", "block_order": 3, "text": "Sec0 short id."},
                ],
            }
        ]
    }
    wire_payload, a2c, c2a = encode_wire_id_aliases(IllustrationScopeStage.EXTRACT, raw_input)
    unit0 = wire_payload["units"][0]
    assert unit0["source_unit_id"] == "u1"
    assert unit0["scene_id"] == "s1"
    assert [b["block_id"] for b in unit0["blocks"]] == ["b1", "b-0", "b-atomic", "sec0-b0"]
    assert a2c == {"u1": long_unit, "s1": long_scene, "b1": uuid_b1}
    assert c2a == {long_unit: "u1", long_scene: "s1", uuid_b1: "b1"}
    # Original input is never mutated.
    assert raw_input["units"][0]["source_unit_id"] == long_unit
    assert raw_input["units"][0]["blocks"][0]["block_id"] == uuid_b1

    # Repair summary rewrites long canonical IDs back to wire aliases (longest-first).
    rewritten = rewrite_repair_ids_to_wire(
        f"нет покрытия {long_unit} и неверный блок {uuid_b1} в сцене {long_scene}",
        c2a,
    )
    assert rewritten == "нет покрытия u1 и неверный блок b1 в сцене s1"

    # Decode restores canonical IDs in mentions, facts, covered_source_unit_ids; raw IDs pass through.
    raw_dto = IllustrationExtractResponse(
        mentions=(
            IllustrationMentionDTO("m1", "Alice", "person", None, "b1", "Alice"),
            IllustrationMentionDTO("m2", "Bob", "person", None, "b-0", "Bob"),
        ),
        facts=(
            IllustrationFactDTO(
                "f1", "m1", "permanent", True, False, "Высокая", "Tall", "b1", "tall"
            ),
        ),
        covered_source_unit_ids=("u1",),
        complete=True,
    )
    decoded = decode_wire_id_aliases(raw_dto, a2c)
    assert decoded.mentions[0].quote_block_id == uuid_b1
    assert decoded.mentions[1].quote_block_id == "b-0"
    assert decoded.facts[0].quote_block_id == uuid_b1
    assert decoded.covered_source_unit_ids == (long_unit,)

    # Full pipeline round-trip with 36-char UUID block_id + repair turn verifying wire aliases!
    extract_calls = 0
    seen_wire_inputs: list[dict[str, Any]] = []
    seen_repair_texts: list[str] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal extract_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            extract_calls += 1
            seen_wire_inputs.append(data)
            if req.repair_turns:
                seen_repair_texts.append(req.repair_turns[0][1])
            u = data["units"][0]
            blk = u["blocks"][0]
            if extract_calls == 1:
                # Omit covered_source_unit_ids to trigger repair mentioning source_unit_id!
                return IllustrationExtractV2Response(
                    mentions=(),
                    facts=(),
                    covered_source_unit_ids=(),
                    complete=True,
                )
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        mention_id="m1",
                        name="Alice",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(blk, "Alice"),
                        form=None,
                    ),
                ),
                facts=(
                    IllustrationFactV2DTO(
                        fact_id="f1",
                        subject_mention_id="m1",
                        temporal_scope="permanent",
                        description_ru="Высокого роста",
                        description_en="Tall stature",
                        slots=("silhouette",),
                        operation="set",
                        evidence=_evidence(blk, "tall"),
                    ),
                ),
                covered_source_unit_ids=(u["source_unit_id"],),
                complete=True,
            )
        raise AssertionError(req.kind)

    h = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-long-1", "Ch 1", [(uuid_b1, "Alice was tall.")])],
        handler=_handler,
        book_id="book-wire-extract",
    )
    ref, gen_id = _create_and_plan(h)
    await _drain_ref_tasks(h, ref)

    assert extract_calls == 2
    assert seen_wire_inputs[0]["units"][0]["blocks"][0]["block_id"] == "b1"
    assert seen_wire_inputs[0]["units"][0]["source_unit_id"] == "u1"
    assert seen_repair_texts and "u1" in seen_repair_texts[0]
    assert uuid_b1 not in seen_repair_texts[0]

    # Persisted scope.summary["request_input"] and fact payload remain strictly canonical!
    with h.uow.read_transaction() as tx:
        ex_scope = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
        assert ex_scope.state is IllustrationScopeState.ACCEPTED
        assert ex_scope.summary["request_input"]["units"][0]["blocks"][0]["block_id"] == uuid_b1
        facts_reg, _ = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.FACT
        )
        assert len(facts_reg) == 1
        assert facts_reg[0].raw_payload()["block_id"] == uuid_b1


async def test_design_selection_filters_one_off_background_entities(tmp_path: Path) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            unit, = data["units"]
            b0, b1 = unit["blocks"]
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        "m-bg", "Passerby", "person", None, _evidence(b0, "Passerby"),
                        IllustrationFormEvidenceDTO("human", "man", "adult", _evidence(b0, "a man")),
                    ),
                    IllustrationMentionV2DTO(
                        "m-perm", "Alice", "person", None, _evidence(b0, "Alice"),
                        IllustrationFormEvidenceDTO("human", "woman", "adult", _evidence(b0, "a woman")),
                    ),
                    IllustrationMentionV2DTO(
                        "m-rec1", "Bob", "person", None, _evidence(b0, "Bob"),
                        IllustrationFormEvidenceDTO("human", "boy", "child", _evidence(b0, "a boy")),
                    ),
                    IllustrationMentionV2DTO("m-rec2", "Bob", "person", None, _evidence(b1, "Bob"), None),
                ),
                facts=(
                    IllustrationFactV2DTO(
                        "f-bg", "m-bg", "episodic", "Держит зонт", "Holding an umbrella",
                        ("accessory",), "set", _evidence(b0, "umbrella"),
                    ),
                    IllustrationFactV2DTO(
                        "f-perm", "m-perm", "permanent", "Шрам на щеке", "Scar on cheek",
                        ("mark",), "set", _evidence(b0, "scar"),
                    ),
                ),
                covered_source_unit_ids=(unit["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(decisions=tuple(
                IllustrationAliasDecisionDTO(
                    pair["pair_id"], "same_entity" if pair["left"]["name"] == pair["right"]["name"] else "different", (),
                )
                for pair in data["pairs"]
            ))
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        assert data["form_class_en"] == "boy"
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("silhouette",), "Lean build", "design_assumption", (), "Деталь силуэта"),),
        )

    h = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            (
                "sec-1",
                "Ch 1",
                [
                    ("b-0", "Passerby, a man, held an umbrella. Alice, a woman, showed her scar. Bob, a boy, smiled."),
                    ("b-1", "Bob waved goodbye."),
                ],
            )
        ],
        handler=_handler,
        book_id="book-design-filter",
    )
    ref, gen_id = _create_and_plan(h)
    await _drain_ref_tasks(h, ref)
    with h.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.ENTITY)
        by_id = {entity.entity_id: entity.raw_payload() for entity in entities}
        assert {entity["canonical_name"]: entity["mention_count"] for entity in by_id.values()} == {
            "Passerby": 1, "Alice": 1, "Bob": 2,
        }
        cards, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.DESIGN)
        card, = cards
        assert by_id[card.entity_id]["canonical_name"] == "Bob"


def test_build_bounded_design_input_episodic_context_only_and_extract_back_applicable_instruction() -> None:
    from linguary.application.illustration_context import _STAGE_INSTRUCTIONS

    policy = IllustrationPolicy()
    sizer = _real_sizer()
    entity = {"entity_id": "ent-nick", "canonical_name": "Nick", "entity_kind": "person"}
    p1 = {
        "fact_id": "f-p1",
        "temporal_scope": "permanent",
        "position_key": format_position_key(0, 0, 0),
        "description_ru": "Светлые волосы",
        "description_en": "Light hair",
    }
    p2 = {
        "fact_id": "f-p2",
        "temporal_scope": "permanent",
        "position_key": format_position_key(0, 0, 5),
        "description_ru": "Высокий рост",
        "description_en": "Tall stature",
    }
    ep1 = {
        "fact_id": "f-e1",
        "temporal_scope": "episodic",
        "position_key": format_position_key(0, 1, 0),
        "description_ru": "В тёмном плаще",
        "description_en": "Wearing a dark cloak",
    }
    ep2 = {
        "fact_id": "f-e2",
        "temporal_scope": "episodic",
        "position_key": format_position_key(0, 2, 0),
        "description_ru": "Держит фонарь",
        "description_en": "Holding a lantern",
    }
    ep3 = {
        "fact_id": "f-e3",
        "temporal_scope": "episodic",
        "position_key": format_position_key(0, 3, 0),
        "description_ru": "В шляпе",
        "description_en": "Wearing a hat",
    }

    # Exactly 1 permanent fact + 3 episodic facts -> episodic_context_only has up to 2 earliest episodic facts,
    # while facts/non_permanent_context_only/omitted counts remain unchanged.
    one_perm = _build_bounded_design_input(
        entity=entity,
        facts=[p1, ep3, ep1, ep2],
        sizer=sizer,
        book_id="b1",
        conditions_id=None,
        policy=policy,
    )
    assert one_perm["non_permanent_context_only"] is False
    assert [f["fact_id"] for f in one_perm["facts"]] == ["f-p1"]
    assert one_perm["omitted_episodic_count"] == 3
    assert one_perm["omitted_fact_count"] == 3
    assert [f["fact_id"] for f in one_perm["episodic_context_only"]] == ["f-e1", "f-e2"]

    # >= 2 permanent facts -> NO episodic_context_only.
    two_perm = _build_bounded_design_input(
        entity=entity,
        facts=[p1, p2, ep1],
        sizer=sizer,
        book_id="b1",
        conditions_id=None,
        policy=policy,
    )
    assert "episodic_context_only" not in two_perm

    # EXTRACT instructions restrict back_applicable=true against episodic clothes/smudges/post-mortem changes.
    extract_instr = _STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "одежд" in extract_instr.casefold()
    assert "посмерт" in extract_instr.casefold() or "временных" in extract_instr.casefold()


async def test_extract_composite_split_preserves_canonical_uuids_and_realiases_children(
    tmp_path: Path,
) -> None:
    """Splitting a composite EXTRACT scope with >16-char UUIDs keeps canonical UUIDs in DB
    while re-aliasing each child wire request to b1/u1 and decoding facts back to canonical UUIDs."""
    from linguary.application.ports.llm import LLMResponseFormatError

    uuid_b1 = "11111111-1111-4111-8111-111111111111"
    uuid_b2 = "22222222-2222-4222-8222-222222222222"
    seen_wire_unit_blocks: list[list[tuple[str, tuple[str, ...]]]] = []
    extract_calls = 0

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal extract_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            extract_calls += 1
            seen_wire_unit_blocks.append(
                [
                    (u["source_unit_id"], tuple(b["block_id"] for b in u["blocks"]))
                    for u in data["units"]
                ]
            )
            total_blocks = sum(len(u["blocks"]) for u in data["units"])
            if total_blocks == 2:
                # Force composite split on provider_truncated.
                raise LLMResponseFormatError("truncated composite extract", truncated=True)
            u = data["units"][0]
            b = u["blocks"][0]
            name = "Alice" if "Alice" in b["text"] else "Bob"
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(f"m-{name}", name, "person", None, _evidence(b, name), None),
                ),
                facts=(
                    IllustrationFactV2DTO(
                        f"f-{name}",
                        f"m-{name}",
                        "permanent",
                        f"Черта {name}",
                        f"Trait {name}",
                        ("silhouette",),
                        "set",
                        _evidence(b, name),
                    ),
                ),
                covered_source_unit_ids=(u["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(decisions=())
        raise AssertionError(req.kind)

    h = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            (
                "sec-split-uuid",
                "Ch 1",
                [(uuid_b1, "Alice stood by the gate."), (uuid_b2, "Bob stood by the tree.")],
            )
        ],
        handler=_handler,
        book_id="book-wire-split-extract",
    )
    ref, gen_id = _create_and_plan(h)
    await _drain_ref_tasks(h, ref)

    # First call was composite (2 blocks -> b1, b2), then split into 2 children (each re-aliased to b1/u1).
    assert extract_calls == 3
    assert seen_wire_unit_blocks[0] == [("u1", ("b1", "b2"))]
    assert seen_wire_unit_blocks[1] == [("u1", ("b1",))]
    assert seen_wire_unit_blocks[2] == [("u1", ("b1",))]

    with h.uow.read_transaction() as tx:
        scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
        children = [s for s in scopes if s.parent_scope_id is not None]
        assert len(children) == 2
        child_block_ids = {
            c.summary["request_input"]["units"][0]["blocks"][0]["block_id"] for c in children
        }
        assert child_block_ids == {uuid_b1, uuid_b2}
        facts_reg, _ = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.FACT
        )
        assert {f.raw_payload()["block_id"] for f in facts_reg} == {uuid_b1, uuid_b2}


async def test_alias_wire_packing_avoids_remainder_at_previous_page_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 24 homonyms produce 45 pairs (star and chain). Model a wire fit of 35 pairs.
    policy = IllustrationPolicy(identity_candidate_page_size=40)
    sections = [
        (f"sec-{i}", f"Chapter {i}", [(f"b-{i}", f"John number {i} spoke quietly.")])
        for i in range(24)
    ]
    alias_batch_sizes: list[int] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            covered = []
            for u in data["units"]:
                covered.append(u["source_unit_id"])
                blk = u["blocks"][0]
                mentions.append(
                    IllustrationMentionV2DTO(
                        mention_id=f"m-{blk['block_id']}",
                        name="John",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(blk, "John"),
                        form=None,
                    )
                )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions),
                facts=(),
                covered_source_unit_ids=tuple(covered),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            pairs = data["pairs"]
            alias_batch_sizes.append(len(pairs))
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict="different", evidence_fact_ids=()
                    )
                    for p in pairs
                )
            )
        raise AssertionError(f"unexpected {req.kind}")

    harness = _seed_book_with_narrative(
        tmp_path, sections_blocks=sections, handler=_handler, policy=policy, book_id="book-24-johns"
    )
    real_sizer_for = harness.runtime.sizer_for

    class AliasSizer:
        def measure(self, req: LLMRequest[Any]) -> RequestWireSnapshot:
            count = len(json.loads(req.input_text)["pairs"])
            return RequestWireSnapshot(
                sha256=sha256(req.input_text.encode()).hexdigest(),
                size_bytes=policy.initial_target_bytes + (count - 35) * 200,
            )

    def sizer_for(revision, stage, scope_stage=None):
        if scope_stage is IllustrationScopeStage.ALIAS:
            return AliasSizer()
        return real_sizer_for(revision, stage, scope_stage)

    monkeypatch.setattr(harness.runtime, "sizer_for", sizer_for)
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert alias_batch_sizes == [35, 10]
    with harness.uow.transaction() as tx:
        entities, total = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.ENTITY
        )
        assert total == 24 and len(entities) == 24


def test_build_alias_candidate_pairs_linear_star_chain_homonym_hint_and_anon_dedup() -> None:
    # 1. k=68 identical-name mentions -> exactly 2*68 - 3 = 133 pairs (linear, not C(68,2)=2278).
    mentions_68 = [
        {
            "mention_key": f"m-{i:03d}",
            "name": "Harry",
            "entity_kind": "person",
            "position_key": format_position_key(i // 10, i % 10, 0),
        }
        for i in range(68)
    ]
    fact_counts = {"m-042": 5}
    pairs_68 = build_alias_candidate_pairs(mentions_68, fact_counts=fact_counts)
    assert len(pairs_68) == 133
    # Permuting input order produces identical pairs!
    assert build_alias_candidate_pairs(list(reversed(mentions_68)), fact_counts=fact_counts) == pairs_68
    # m-042 has the most facts so it is the star anchor connected to all 67 others.
    anchor_neighbors = {b if a == "m-042" else a for a, b in pairs_68 if "m-042" in (a, b)}
    assert len(anchor_neighbors) == 67

    # 2. Homonym on anchor: anchor is different from all group[1:], while chain links group[1:] together.
    small_6 = [
        {
            "mention_key": f"p-{i}",
            "name": "George",
            "entity_kind": "person",
            "position_key": format_position_key(0, i, 0),
        }
        for i in range(6)
    ]
    pairs_6 = build_alias_candidate_pairs(small_6, fact_counts={"p-0": 3})
    assert len(pairs_6) == 2 * 6 - 3
    diff_edges = [p for p in pairs_6 if "p-0" in p]
    same_edges = [p for p in pairs_6 if "p-0" not in p]
    clusters = resolve_verdict_graph_clusters(
        [m["mention_key"] for m in small_6],
        same_edges=same_edges,
        diff_edges=diff_edges,
    )
    assert ("p-0",) in clusters
    assert ("p-1", "p-2", "p-3", "p-4", "p-5") in clusters

    # 3. alias_of_hint on a lower-ranked group member is preserved in cross-group reps.
    hint_mentions = [
        {
            "mention_key": f"boy-{i}",
            "name": "the boy",
            "entity_kind": "person",
            "position_key": format_position_key(0, i, 0),
            **({"alias_of_hint": "Harry Potter"} if i == 5 else {}),
        }
        for i in range(6)
    ] + [
        {
            "mention_key": "hp-0",
            "name": "Harry Potter",
            "entity_kind": "person",
            "position_key": format_position_key(0, 10, 0),
        }
    ]
    hint_pairs = build_alias_candidate_pairs(hint_mentions)
    assert ("boy-5", "hp-0") in hint_pairs

    # 4. Anonymous descriptor context blocking deduplicates repeated neighbor names.
    anon_mentions: list[dict[str, Any]] = [
        {
            "mention_key": "m-anon",
            "name": "the giant",
            "entity_kind": "person",
            "position_key": format_position_key(0, 10, 0),
        }
    ]
    for i in range(10):
        anon_mentions.append(
            {
                "mention_key": f"m-harry-{i:02d}",
                "name": "Harry",
                "entity_kind": "person",
                "position_key": format_position_key(0, 11 + i, 0),
            }
        )
    for j in range(3):
        anon_mentions.append(
            {
                "mention_key": f"m-other-{j}",
                "name": f"Friend{j}",
                "entity_kind": "person",
                "position_key": format_position_key(0, 30 + j, 0),
            }
        )
    anon_pairs = build_alias_candidate_pairs(anon_mentions)
    anon_targets = {b if a == "m-anon" else a for a, b in anon_pairs if "m-anon" in (a, b)}
    assert anon_targets == {"m-harry-00", "m-other-0", "m-other-1", "m-other-2"}


async def test_suggested_glossary_localizes_entity_without_design_explosion_and_dedupes_chapters(
    tmp_path: Path,
) -> None:
    from linguary.application.analysis_pass_cache import decode_pass, encode_pass
    from linguary.application.illustration_context import (
        _collect_book_glossary_terms_ru,
        collect_book_glossary_entries,
    )
    from linguary.application.llm_dto import GlossaryCandidateResponse, NarrativeAnalysisResponse
    from linguary.domain import (
        AnalysisPassKind,
        AnalysisPassResult,
        ChapterAnalysis,
        CoverageStatus,
        GlossaryCandidate,
        TreatmentPlan,
    )
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            unit, = data["units"]
            block, = unit["blocks"]
            mentions = ()
            if block["block_id"] == "b-0":
                mentions = (
                    IllustrationMentionV2DTO(
                        "m-quirrell", "Quirrell", "person", None, _evidence(block, "Quirrell"),
                        IllustrationFormEvidenceDTO("human", "man", "adult", _evidence(block, "a nervous man")),
                    ),
                    IllustrationMentionV2DTO(
                        "m-dumbledore", "Dumbledore", "person", None, _evidence(block, "Dumbledore"),
                        IllustrationFormEvidenceDTO("human", "man", "adult", _evidence(block, "an older man")),
                    ),
                    IllustrationMentionV2DTO(
                        "m-dumbledore2", "Dumbledore", "person", None, _evidence(block, "Dumbledore", 2), None,
                    ),
                )
            return IllustrationExtractV2Response(
                mentions=mentions, facts=(), covered_source_unit_ids=(unit["source_unit_id"],), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("hair",), "Long hair", "design_assumption", (), "Деталь причёски"),),
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-0", "Ch 1", [("b-0", "Quirrell, a nervous man, spoke with Dumbledore, an older man. Dumbledore nodded.")]),
            ("sec-1", "Ch 2", [("b-1", "Later in the corridor.")]),
        ],
        handler=_handler,
        book_id="book-suggested-gloss",
    )

    # Seed:
    # Dumbledore has an approved term and recurs. Quirrell has one occurrence and suggested translations.
    # - Also test chapter dedup: sec-0 has BOTH ChapterAnalysis ("Квиррелл") and NARRATIVE pass;
    #   sec-1 has ChapterAnalysis ("Квиррел"). Frequency without double counting: tie (1 vs 1) -> sec-0 wins ("Квиррелл")!
    with harness.uow.transaction() as tx:
        tx.glossary.save(
            TermConcept(
                id="c-dumbledore",
                book_id=harness.book_id,
                type=ConceptType.PERSON,
                canonical_source_text="Dumbledore",
                status=TermStatus.APPROVED,
                variants=(
                    TermVariant(
                        concept_id="c-dumbledore",
                        language="ru",
                        text="Дамблдор",
                        status=TermStatus.APPROVED,
                    ),
                ),
            )
        )
        # Put conflicting candidate "Квиррел" into sec-0 NARRATIVE pass to prove ChapterAnalysis
        # deduplicates sec-0 (without dedup, "Квиррел" would have count 2 and beat "Квиррелл"!).
        pass_sec0 = next(
            p
            for p in tx.analyses.list_passes_for_book(
                harness.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key=""
            )
            if p.section_id == "sec-0"
        )
        dec0 = decode_pass(pass_sec0.payload, pass_kind=AnalysisPassKind.NARRATIVE)
        assert isinstance(dec0, NarrativeAnalysisResponse)
        enc0 = encode_pass(
            NarrativeAnalysisResponse(
                translation_instructions=dec0.translation_instructions,
                chapter_summary=dec0.chapter_summary,
                glossary_candidates=(
                    GlossaryCandidateResponse(
                        source_text="Quirrell",
                        type=ConceptType.PERSON,
                        suggested_translation="Квиррел",
                        confidence=0.9,
                        model_flagged_review=False,
                    ),
                ),
                context_facts=dec0.context_facts,
                scenes=dec0.scenes,
            )
        )
        enc0["input_suggestions"] = list(pass_sec0.payload["input_suggestions"])
        enc0["input_context"] = dict(pass_sec0.payload["input_context"])
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=pass_sec0.id,
                book_id=pass_sec0.book_id,
                section_id=pass_sec0.section_id,
                pass_kind=pass_sec0.pass_kind,
                scope_key=pass_sec0.scope_key,
                input_sha256=pass_sec0.input_sha256,
                output_sha256=canonical_sha(enc0),
                conditions_id=pass_sec0.conditions_id,
                attempt_id=pass_sec0.attempt_id,
                payload=enc0,
            )
        )
        pass_sec1 = next(
            p
            for p in tx.analyses.list_passes_for_book(
                harness.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key=""
            )
            if p.section_id == "sec-1"
        )
        enc1 = dict(pass_sec1.payload)
        enc1["input_context"] = {**dict(pass_sec1.payload["input_context"]), "parallel_batch": True}
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=pass_sec1.id,
                book_id=pass_sec1.book_id,
                section_id=pass_sec1.section_id,
                pass_kind=pass_sec1.pass_kind,
                scope_key=pass_sec1.scope_key,
                input_sha256=pass_sec1.input_sha256,
                output_sha256=canonical_sha(enc1),
                conditions_id=pass_sec1.conditions_id,
                attempt_id=pass_sec1.attempt_id,
                payload=enc1,
            )
        )
        tx.analyses.save(
            harness.book_id,
            ChapterAnalysis(
                id="an-sec-0",
                section_id="sec-0",
                coverage_status=CoverageStatus.COMPLETE,
                treatment_plan=TreatmentPlan(section_id="sec-0"),
                translation_instructions="",
                chapter_summary="Ch 1",
                glossary_candidates=(
                    GlossaryCandidate(
                        id="gc-q0",
                        analysis_id="an-sec-0",
                        source_text="Quirrell",
                        type=ConceptType.PERSON,
                        suggested_translation="Квиррелл",
                        confidence=0.9,
                        model_flagged_review=False,
                        requires_review=False,
                    ),
                    GlossaryCandidate(
                        id="gc-d0",
                        analysis_id="an-sec-0",
                        source_text="Dumbledore",
                        type=ConceptType.PERSON,
                        suggested_translation="Дамблдор-кандидат",
                        confidence=0.9,
                        model_flagged_review=False,
                        requires_review=False,
                    ),
                ),
            )
        )
        tx.analyses.save(
            harness.book_id,
            ChapterAnalysis(
                id="an-sec-1",
                section_id="sec-1",
                coverage_status=CoverageStatus.COMPLETE,
                treatment_plan=TreatmentPlan(section_id="sec-1"),
                translation_instructions="",
                chapter_summary="Ch 2",
                glossary_candidates=(
                    GlossaryCandidate(
                        id="gc-q1",
                        analysis_id="an-sec-1",
                        source_text="Quirrell",
                        type=ConceptType.PERSON,
                        suggested_translation="Квиррел",
                        confidence=0.9,
                        model_flagged_review=False,
                        requires_review=False,
                    ),
                    GlossaryCandidate(
                        id="gc-f1",
                        analysis_id="an-sec-1",
                        source_text="FutureTerm",
                        type=ConceptType.FICTIONAL_CONCEPT,
                        suggested_translation="Будущий термин",
                        confidence=0.9,
                        model_flagged_review=False,
                        requires_review=False,
                    ),
                ),
            )
        )

        # Verify collect_book_glossary_entries directly (approved > suggested, anti-spoiler, priority_keys).
        all_entries = collect_book_glossary_entries(tx, harness.book_id)
        assert all_entries["dumbledore"] == ("Dumbledore", "Дамблдор")
        assert all_entries["quirrell"] == ("Quirrell", "Квиррелл")
        assert all_entries["futureterm"] == ("FutureTerm", "Будущий термин")

        ch0_entries = collect_book_glossary_entries(tx, harness.book_id, max_section_order=0)
        assert "quirrell" in ch0_entries
        assert "futureterm" not in ch0_entries

        # priority_keys guarantees a suggested key beats non-priority keys when limit=1!
        prio_terms = _collect_book_glossary_terms_ru(
            tx,
            harness.book_id,
            max_section_order=0,
            priority_keys=frozenset({"quirrell"}),
            limit=1,
        )
        assert prio_terms == {"Quirrell": "Квиррелл"}

    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(
            gen_id, kind=IllustrationRegistryKind.ENTITY
        )
        by_name = {e.raw_payload()["canonical_name"]: e.raw_payload() for e in entities}
        assert by_name["Dumbledore"]["glossary_translation_ru"] == "Дамблдор"
        assert by_name["Quirrell"]["glossary_translation_ru"] == "Квиррелл"
        assert by_name["Dumbledore"]["mention_count"] == 2
        assert by_name["Quirrell"]["mention_count"] == 1
        cards, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.DESIGN)
        card, = cards
        assert card.entity_id == by_name["Dumbledore"]["entity_id"]






async def test_v2_reference_counts_text_occurrences_and_designs_anonymous_forms(tmp_path: Path) -> None:
    book_text = "Mara was short. Mara looked tall. Mara the keeper, a tall woman without a hat, watched Mara leave. Mara's silver hair shone. Later Mara became a cat."
    block_id = "11111111-2222-4333-8444-555555555555"
    design_inputs: list[dict[str, Any]] = []
    reject_cat_card = True

    def handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            assert req.contract_version == 2
            unit = data["units"][0]
            wire_id = unit["blocks"][0]["block_id"]
            assert wire_id != block_id

            def evidence(text: str, occurrence: int = 1) -> TextEvidenceDTO:
                return TextEvidenceDTO(wire_id, book_text, text, occurrence)

            human = IllustrationFormEvidenceDTO(
                "human", "woman", "adult", evidence("a tall woman without a hat"),
            )
            cat = IllustrationFormEvidenceDTO("nonhuman", "cat", None, evidence("became a cat"))
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        "m1", "Mara" if req.repair_turns else "Future Name", "person", None,
                        evidence("Mara the keeper"), human,
                    ),
                    IllustrationMentionV2DTO(
                        "m2", "Mara", "person", None, evidence("Mara", 3),
                        IllustrationFormEvidenceDTO("human", "lady", "adult", human.evidence),
                    ),
                    IllustrationMentionV2DTO("m3", "Mara", "person", None, evidence("Mara", 2), None),
                    IllustrationMentionV2DTO("m4", "Mara", "person", None, evidence("Mara", 6), cat),
                    IllustrationMentionV2DTO("m5", "Mara", "person", None, evidence("Mara"), None),
                ),
                facts=(
                    IllustrationFactV2DTO("old-stature", "m5", "permanent", "Низкая", "Short stature",
                                          ("silhouette",), "set", evidence("was short")),
                    IllustrationFactV2DTO("Mara-tall", "m3", "permanent", "Высокая", "Tall stature",
                                          ("silhouette",), "set", evidence("looked tall")),
                    IllustrationFactV2DTO("no-hat", "m1", "permanent", "Без шляпы", "No hat",
                                          ("headwear",), "clear", evidence("without a hat")),
                    IllustrationFactV2DTO("f2", "m1", "permanent", "Седая", "Pale hair",
                                          ("hair",), "set", evidence("silver hair")),
                ),
                covered_source_unit_ids=(unit["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            assert req.contract_version == 1
            return IllustrationAliasResponse(decisions=tuple(
                IllustrationAliasDecisionDTO(pair["pair_id"], "same_entity", ())
                for pair in data["pairs"]
            ))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            block, = data["blocks"]
            return IllustrationCandidatesV2Response(
                data["scene_id"], (
                    IllustrationCandidateEventV2DTO(
                        "transform", "Превращение", "Мара стала кошкой", "Смена облика", "action",
                        TextEvidenceDTO(block["block_id"], book_text, "Mara became a cat", 1),
                        (TextEvidenceDTO(block["block_id"], book_text, "Mara", 6),),
                        (), block["block_id"],
                    ),
                ), None, (block["source_unit_id"],), True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                (cid,), (IllustrationSelectionReasonDTO(cid, "Смена облика"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                "Subject 1 lands on the floor", "In the foreground", "Indoors", "Low angle", "Soft shadows",
                caption_en="The cat lands on the floor",
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        assert "Mara" not in req.input_text and "The Keeper's Story" not in req.input_text
        assert "Pale hair" not in req.input_text and "silver hair" not in req.input_text
        policy = IllustrationPolicy()
        cap = policy.max_request_bytes if req.repair_turns else policy.initial_target_bytes
        assert _real_sizer().measure(req).size_bytes <= cap

        def _parts_for_card(card: dict[str, Any], *, count_human_attempt: bool) -> tuple[IllustrationVisualPartDTO, ...]:
            human = card["family"] == "human"
            assumption = IllustrationVisualPartDTO(
                ("face" if human else "silhouette",),
                "Even facial contours" if human else ("Mara with green fur" if reject_cat_card else "Small feline silhouette"),
                "design_assumption", (), "Деталь для силуэта",
            )
            parts = [assumption]
            if human:
                attempts = sum(item["family"] == "human" for item in design_inputs) if count_human_attempt else 1
                stature, = (fact for fact in card["facts"] if fact.get("description_en") == "Tall stature")
                parts.append(IllustrationVisualPartDTO(
                    ("silhouette",), "Short stature" if attempts == 1 else "Tall stature",
                    "source_fact", (stature["fact_id"],), None,
                ))
                if attempts == 2:
                    parts.append(IllustrationVisualPartDTO(
                        ("headwear",), "Wide hat", "design_assumption", (), "Деталь головного убора",
                    ))
            return tuple(parts)

        if "cards" in data:
            assert req.contract_version == 3
            return IllustrationDesignBatchV2Response(tuple(
                IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], _parts_for_card(c, count_human_attempt=False))
                for c in data["cards"]
            ))
        assert req.contract_version == 2
        design_inputs.append(data)
        return IllustrationDesignV2Response(data["form_key"], _parts_for_card(data, count_human_attempt=True))


    harness = _seed_book_with_narrative(
        tmp_path, sections_blocks=[("sec-1", "The Keeper's Story", [(block_id, book_text)])],
        handler=handler, policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
    )
    chapter = IllustrationChapter(harness.uow, source=harness.source, runtime=harness.runtime)
    ref, generation_id = _create_and_plan(harness, chapter=chapter)
    await _drain_ref_tasks(harness, ref, chapter=chapter)
    with harness.uow.read_transaction() as tx:
        failed, = tx.illustrations.list_scopes(generation_id, state=IllustrationScopeState.FAILED)
        assert failed.stage is IllustrationScopeStage.DESIGN
        assert failed.reason_code == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
        generation = tx.illustrations.get_generation(harness.book_id, generation_id)
        assert generation is not None and generation.calls_reserved == 0
    assert [data["family"] for data in design_inputs].count("nonhuman") == 3

    reject_cat_card = False
    service = IllustrationService(harness.uow, provider_ready_fn=lambda: True, source_snapshot_fn=harness.source.snapshot)
    await service.retry(harness.book_id, expected_revision=1, expected_generation_id=generation_id)
    await _drain_ref_tasks(harness, ref, chapter=chapter)
    assert [data["family"] for data in design_inputs].count("human") == 3
    extract_requests = [r for r in harness.client.requests if r.kind is LLMResponseKind.ILLUSTRATION_EXTRACT]
    assert len(extract_requests) == 2 and extract_requests[1].repair_turns

    assert {data["family"] for data in design_inputs} == {"human", "nonhuman"}
    assert "Tall stature" in str(next(data for data in design_inputs if data["family"] == "human"))
    assert "Tall stature" not in str(next(data for data in design_inputs if data["family"] == "nonhuman"))
    assert all("Short stature" not in str(data) for data in design_inputs)

    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(generation_id, kind=IllustrationRegistryKind.ENTITY)
        assert len(entities) == 1
        assert entities[0].raw_payload()["mention_count"] == 4
        cards, _ = tx.illustrations.query_registry_items(generation_id, kind=IllustrationRegistryKind.DESIGN)
        assert {card.item_key for card in cards} == {
            f"card:{entities[0].entity_id}:{data['form_key']}" for data in design_inputs
        }
        assert all(card.raw_payload()["schema_version"] == 2 for card in cards)
        facts, _ = tx.illustrations.query_registry_items(generation_id, kind=IllustrationRegistryKind.FACT)
        human_card = next(card.raw_payload() for card in cards if card.raw_payload()["family"] == "human")
        assert human_card["visual_anchor_en"] == "Tall stature, Even facial contours."
        assert human_card["parts"][0]["fact_ids"] == [
            next(fact.item_key for fact in facts if fact.raw_payload()["description_en"] == "Tall stature")
        ]
        late_fact = next(fact for fact in facts if fact.raw_payload()["description_en"] == "Pale hair")
        assert late_fact.position_key == format_position_key(0, 0, book_text.index("silver hair") + len("silver hair"))
        assert late_fact.raw_payload()["block_id"] == block_id
        chapter_scope, = tx.illustrations.list_scopes(generation_id, stage=IllustrationScopeStage.CHAPTER)
        assert chapter_scope.state is IllustrationScopeState.ACCEPTED and chapter_scope.payload is not None
        moment, = chapter_scope.payload["moments"]
        assert "Subject 1 (cat): Small feline silhouette." in moment["prompt_en"]
        assert "Even facial contours" not in moment["prompt_en"] and "Pale hair" not in moment["prompt_en"]


@pytest.mark.parametrize(
    ("form_block_id", "proof", "form_class", "repair_detail"),
    [
        ("foreign-block", "a woman", "woman", "недопустимый блок облика"),
        ("b-1", "a tall woman", "woman", "evidence_text не найден внутри quote. Облик упоминания m"),
        ("b-1", "a woman", "женщина", "общий класс на английском"),
    ],
)
async def test_v2_extract_rejects_invalid_form(
    tmp_path: Path, form_block_id: str, proof: str, form_class: str, repair_detail: str,
) -> None:
    text = "Mara, a woman, stood at the door."

    def handler(req: LLMRequest[Any], attempt: int) -> IllustrationExtractV2Response:
        assert req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT
        if attempt > 1:
            assert repair_detail in req.repair_turns[0][1]
        units = json.loads(req.input_text)["units"]
        return IllustrationExtractV2Response(
            mentions=(IllustrationMentionV2DTO(
                "m", "Mara", "person", None, TextEvidenceDTO("b-1", text, "Mara", 1),
                IllustrationFormEvidenceDTO(
                    "human", form_class, "adult", TextEvidenceDTO(form_block_id, text, proof, 1),
                ),
            ),),
            facts=(), covered_source_unit_ids=tuple(unit["source_unit_id"] for unit in units), complete=True,
        )

    harness = _seed_book_with_narrative(
        tmp_path, sections_blocks=[("sec-1", "Chapter 1", [("b-1", text)])],
        handler=handler, policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
    )
    ref, generation_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert len(harness.client.requests) == 3
    with harness.uow.read_transaction() as tx:
        scope, = tx.illustrations.list_scopes(generation_id)
        assert scope.state is IllustrationScopeState.FAILED
        assert scope.reason_code == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
        generation = tx.illustrations.get_generation(harness.book_id, generation_id)
        assert generation is not None and generation.calls_reserved == 0


@pytest.mark.parametrize("tight_budget", [False, True], ids=["eligibility", "repair-reserve"])
async def test_v2_design_planning(tmp_path: Path, tight_budget: bool) -> None:
    text = "Mara, a woman, stood. Ivo, a man, watched. A manor loomed. Mara sat. The manor darkened."

    def evidence(excerpt: str, occurrence: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO("b-1", text, excerpt, occurrence)

    def handler(req: LLMRequest[Any], _attempt: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", "Mara", "person", None, evidence("Mara"),
                                            IllustrationFormEvidenceDTO("human", "woman", "adult", evidence("a woman"))),
                    IllustrationMentionV2DTO("m2", "Mara", "person", None, evidence("Mara", 2), None),
                    IllustrationMentionV2DTO("i1", "Ivo", "person", None, evidence("Ivo"),
                                            IllustrationFormEvidenceDTO("human", "man", "adult", evidence("a man"))),
                    IllustrationMentionV2DTO("i2", "Ivo", "person", None, evidence("Ivo"), None),
                    IllustrationMentionV2DTO("l1", "manor", "location", None, evidence("manor"),
                                            IllustrationFormEvidenceDTO("nonhuman", "manor", None, evidence("A manor"))),
                    IllustrationMentionV2DTO("l2", "manor", "location", None, evidence("manor", 2), None),
                ),
                facts=(), covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            assert all(pair["entity_kind"] == "person" for pair in data["pairs"])
            return IllustrationAliasResponse(decisions=tuple(
                IllustrationAliasDecisionDTO(pair["pair_id"], "same_entity", ()) for pair in data["pairs"]
            ))
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("silhouette",), "Lean build", "design_assumption", (), "Деталь силуэта"),),
        )

    policy = (
        IllustrationPolicy(
            policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
            # Leave room for EXTRACT while keeping the 2200-byte DESIGN target.
            max_request_bytes=5700, repair_reserve_bytes=3500,
        )
        if tight_budget else IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY)
    )
    harness = _seed_book_with_narrative(
        tmp_path, sections_blocks=[("sec-1", "Chapter 1", [("b-1", text)])],
        handler=handler, policy=policy,
    )
    ref, generation_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)
    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(generation_id, kind=IllustrationRegistryKind.ENTITY)
        by_name = {item.raw_payload()["canonical_name"]: item.raw_payload() for item in entities}
        assert {name: entity["mention_count"] for name, entity in by_name.items()} == {"Mara": 2, "Ivo": 1}
        scope, = tx.illustrations.list_scopes(generation_id, stage=IllustrationScopeStage.DESIGN)
        assert scope.summary["entity_id"] == by_name["Mara"]["entity_id"]
        if tight_budget:
            revision = tx.illustrations.get_head(harness.book_id).settings_revision
            assert revision is not None
            request = IllustrationContext.build(scope, harness.source.snapshot(tx, harness.book_id), revision.settings)
            size = harness.runtime.sizer_for(revision, LLMCallStage.ILLUSTRATION_REFERENCE).measure(request).size_bytes
            assert policy.initial_target_bytes < size <= policy.max_request_bytes
            assert scope.state is IllustrationScopeState.FAILED
            assert scope.reason_code == IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value
            assert scope.task_id is None and scope.attempt_id is None
            generation = tx.illustrations.get_generation(harness.book_id, generation_id)
            assert generation is not None and generation.state is IllustrationGenerationState.FAILED
            assert generation.calls_reserved == 0
            assert all(request.kind is not LLMResponseKind.ILLUSTRATION_DESIGN for request in harness.client.requests)
        else:
            assert scope.state is IllustrationScopeState.ACCEPTED


async def test_v2_extract_packing_and_deterministic_glossary_person_merge(tmp_path: Path) -> None:
    """MR 3a / MR 1A: v2 packs up to 24 scenes, skips locations in ALIAS, and merges glossary exact names."""
    from dataclasses import replace
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    alias_pairs_seen: list[tuple[str, str, str]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    text = str(blk["text"])
                    bid = str(blk["block_id"])
                    if "Harry Potter" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-hp-{bid}", "Harry Potter", "person", None,
                                TextEvidenceDTO(bid, text, "Harry Potter", 1),
                                IllustrationFormEvidenceDTO("human", "boy", "child", TextEvidenceDTO(bid, text, "Harry Potter", 1)),
                            )
                        )
                    if "the boy" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-boy-{bid}", "the boy", "person", None,
                                TextEvidenceDTO(bid, text, "the boy", 1), None,
                            )
                        )
                    if "Mr Dursley" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-mr-{bid}", "Mr Dursley", "person", None,
                                TextEvidenceDTO(bid, text, "Mr Dursley", 1), None,
                            )
                        )
                    if "Mrs Dursley" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-mrs-{bid}", "Mrs Dursley", "person", None,
                                TextEvidenceDTO(bid, text, "Mrs Dursley", 1), None,
                            )
                        )
                    if "John" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-john-{bid}", "John", "person", None,
                                TextEvidenceDTO(bid, text, "John", 1), None,
                            )
                        )
                    if "Privet Drive" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-loc-{bid}", "Privet Drive", "location", None,
                                TextEvidenceDTO(bid, text, "Privet Drive", 1), None,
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
                verdict = "same_entity" if {ln, rn} == {"the boy", "Harry Potter"} else "different"
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], verdict, ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Slender boy", "design_assumption", (), "Силуэт"),),
            )
        raise AssertionError(req.kind)

    # 25 scenes in ch0 (should pack into 2 EXTRACT pages: 24 scenes + 1 scene) + ch1 with anonymous "the boy".
    ch0_blocks = [
        (f"c0-b{i}", f"Harry Potter walked past Privet Drive as Mr Dursley and Mrs Dursley watched John in scene {i}.")
        for i in range(13)
    ] + [
        (f"c0-b{i}", f"Rain fell quietly in scene {i}.")
        for i in range(13, 25)
    ]
    ch1_blocks = [
        ("c1-b0", "Harry Potter stepped inside while the boy held a lantern near John on Privet Drive."),
    ]
    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Chapter 1", ch0_blocks), ("sec-1", "Chapter 2", ch1_blocks)],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr3a-ref",
    )
    # Replace ch0 narrative scenes with 25 distinct scenes and add approved glossary concepts.
    with harness.uow.transaction() as tx:
        p0 = next(
            p for p in tx.analyses.list_passes_for_book(harness.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="")
            if p.section_id == "sec-0"
        )
        enc0 = encode_pass(
            NarrativeAnalysisResponse(
                translation_instructions="Ровный стиль.",
                chapter_summary="Rain fell over the neighborhood.",
                scenes=tuple(
                    QuotedSceneResponse(
                        start_block_id=f"c0-b{i}", end_block_id=f"c0-b{i}",
                        summary=f"Сцена {i}", location="Privet Drive", participants=("Harry Potter",),
                    )
                    for i in range(25)
                ),
            )
        )
        enc0["input_suggestions"] = list(p0.payload["input_suggestions"])
        enc0["input_context"] = dict(p0.payload["input_context"])
        tx.analyses.save_pass(replace(p0, payload=enc0, output_sha256=canonical_sha(enc0)))
        for cid, src, ru in (
            ("c-hp", "Harry Potter", "Гарри Поттер"),
            ("c-mr", "Mr Dursley", "Мистер Дурсль"),
            ("c-mrs", "Mrs Dursley", "Миссис Дурсль"),
        ):
            tx.glossary.save(
                TermConcept(
                    id=cid, book_id=harness.book_id, type=ConceptType.PERSON,
                    canonical_source_text=src, status=TermStatus.APPROVED,
                    variants=(TermVariant(concept_id=cid, language="ru", text=ru, status=TermStatus.APPROVED),),
                )
            )

    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    # 1. EXTRACT packed ch0's 25 scenes into 2 pages ([24, 1]) + ch1 (1 page) = 3 EXTRACT calls total!
    extract_reqs = [r for r in harness.client.requests if r.kind is LLMResponseKind.ILLUSTRATION_EXTRACT]
    ch0_unit_counts = [len(json.loads(r.input_text)["units"]) for r in extract_reqs if "c0-b" in r.input_text]
    assert ch0_unit_counts == [24, 1]

    # 2. ALIAS skipped all locations, exact-name glossary intra-group pairs, and polar Mr vs Mrs conflicts,
    #    while keeping non-glossary John homonyms and cross-chapter anonymous "the boy"!
    assert all(kind == "person" for kind, _, _ in alias_pairs_seen)
    assert not any(ln == rn == "Harry Potter" for _, ln, rn in alias_pairs_seen)
    assert not any(ln == rn == "Mr Dursley" for _, ln, rn in alias_pairs_seen)
    assert not any(ln == rn == "Mrs Dursley" for _, ln, rn in alias_pairs_seen)
    assert not any({ln, rn} == {"Mr Dursley", "Mrs Dursley"} for _, ln, rn in alias_pairs_seen)
    assert any(ln == rn == "John" for _, ln, rn in alias_pairs_seen)
    assert any({ln, rn} == {"the boy", "Harry Potter"} for _, ln, rn in alias_pairs_seen)

    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.ENTITY)
        by_name = {item.raw_payload()["canonical_name"]: item.raw_payload() for item in entities}
        assert by_name["Harry Potter"]["mention_count"] == 15  # 14 Harry Potter + 1 "the boy"
        assert by_name["Mr Dursley"]["mention_count"] == 13
        assert by_name["Mrs Dursley"]["mention_count"] == 13
        # Non-glossary "John" returned "different" in ALIAS -> stayed distinct!
        assert sum(1 for item in entities if item.raw_payload()["canonical_name"] == "John") == 14
        # Stray location mentions returned by EXTRACT are filtered out of the v2 person-only registry.
        assert all(item.raw_payload()["entity_kind"] == "person" for item in entities)


async def test_v2_deterministic_person_merge_guards_non_person_concepts_alias_hints_and_shared_surnames(
    tmp_path: Path,
) -> None:
    """Blocker #1 & Minor #4 regression: no false deterministic merges for non-PERSON concepts, differing alias_of_hint, or shared surnames."""
    from linguary.application.illustration_reference import _deterministic_v2_person_merges
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    # 1. Direct unit checks on _deterministic_v2_person_merges
    direct_mentions = [
        {"mention_key": "m-d1", "name": "Dursley", "entity_kind": "person", "alias_of_hint": "Vernon Dursley", "position_key": "0000:0000:00000001"},
        {"mention_key": "m-d2", "name": "Dursley", "entity_kind": "person", "alias_of_hint": "Dudley Dursley", "position_key": "0000:0001:00000001"},
        {"mention_key": "m-w1", "name": "Weasley", "entity_kind": "person", "alias_of_hint": None, "position_key": "0000:0002:00000001"},
        {"mention_key": "m-w2", "name": "Weasley", "entity_kind": "person", "alias_of_hint": None, "position_key": "0000:0003:00000001"},
        {"mention_key": "m-rw1", "name": "Ron Weasley", "entity_kind": "person", "alias_of_hint": None, "position_key": "0000:0004:00000001"},
        {"mention_key": "m-rw2", "name": "Ron Weasley", "entity_kind": "person", "alias_of_hint": "Ron Weasley", "position_key": "0000:0005:00000001"},
    ]
    anchors, edges = _deterministic_v2_person_merges(
        direct_mentions,
        glossary_links={
            "dursley": "c-dursley",
            "weasley": "c-weasley",
            "ron weasley": "c-ron",
            "fred weasley": "c-fred",
        },
    )
    assert set(anchors) == {"m-rw1", "m-rw2"}
    assert edges == [("m-rw1", "m-rw2")]

    # 2. End-to-end reference pipeline check with non-PERSON glossary concepts, differing hints, shared surname, and stray location.
    alias_pairs_seen: list[tuple[str, str]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if "Muggle" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-mug-{bid}", "Muggle", "person", None, TextEvidenceDTO(bid, text, "Muggle", 1), None))
                    if "Prefect" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-pre-{bid}", "Prefect", "person", None, TextEvidenceDTO(bid, text, "Prefect", 1), None))
                    if "Weasley" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-w-{bid}", "Weasley", "person", None, TextEvidenceDTO(bid, text, "Weasley", 1), None))
                    if "Dursley" in text:
                        hint = "Vernon Dursley" if bid == "c0-b0" else "Dudley Dursley"
                        mentions.append(IllustrationMentionV2DTO(f"m-d-{bid}", "Dursley", "person", hint, TextEvidenceDTO(bid, text, "Dursley", 1), None))
                    if "Harry Potter" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-hp-{bid}", "Harry Potter", "person", None, TextEvidenceDTO(bid, text, "Harry Potter", 1), None))
                    if "Privet Drive" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-loc-{bid}", "Privet Drive", "location", None, TextEvidenceDTO(bid, text, "Privet Drive", 1), None))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            decisions = []
            for p in data["pairs"]:
                alias_pairs_seen.append((p["left"]["name"], p["right"]["name"]))
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], "different", ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Dark cloak", "design_assumption", (), "Плащ"),),
            )
        raise AssertionError(req.kind)

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-0", "Chapter 1", [("c0-b0", "Muggle and Prefect met Weasley, Dursley, and Harry Potter on Privet Drive.")]),
            ("sec-1", "Chapter 2", [("c1-b0", "Another Muggle and Prefect saw Weasley, Dursley, and Harry Potter near Privet Drive.")]),
        ],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr3a-ref-guards",
    )
    with harness.uow.transaction() as tx:
        for cid, src, ru, ctype in (
            ("c-muggle", "Muggle", "Магл", ConceptType.FICTIONAL_CONCEPT),
            ("c-prefect", "Prefect", "Староста", ConceptType.TERM),
            ("c-weasley", "Weasley", "Уизли", ConceptType.PERSON),
            ("c-ron", "Ron Weasley", "Рон Уизли", ConceptType.PERSON),
            ("c-fred", "Fred Weasley", "Фред Уизли", ConceptType.PERSON),
            ("c-dursley", "Dursley", "Дурсль", ConceptType.PERSON),
            ("c-hp", "Harry Potter", "Гарри Поттер", ConceptType.PERSON),
        ):
            tx.glossary.save(
                TermConcept(
                    id=cid, book_id=harness.book_id, type=ctype,
                    canonical_source_text=src, status=TermStatus.APPROVED,
                    variants=(TermVariant(concept_id=cid, language="ru", text=ru, status=TermStatus.APPROVED),),
                )
            )

    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    # Only Harry Potter was deterministically merged; Muggle, Prefect, Weasley, and Dursley all went to ALIAS!
    assert not any(ln == rn == "Harry Potter" for ln, rn in alias_pairs_seen)
    for guarded_name in ("Muggle", "Prefect", "Weasley", "Dursley"):
        assert any(ln == rn == guarded_name for ln, rn in alias_pairs_seen), f"{guarded_name} must go to ALIAS"

    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.ENTITY)
        payloads = [item.raw_payload() for item in entities]
        assert all(p["entity_kind"] == "person" for p in payloads)
        assert not any(p["canonical_name"] == "Privet Drive" for p in payloads)
        assert sum(1 for p in payloads if p["canonical_name"] == "Harry Potter") == 1
        for guarded_name in ("Muggle", "Prefect", "Weasley", "Dursley"):
            assert sum(1 for p in payloads if p["canonical_name"] == guarded_name) == 2


async def test_mr1a_person_glossary_short_tokens_and_orphan_cluster_merge(tmp_path: Path) -> None:
    """MR 1A.1: unique non-honorific glossary tokens pre-merge; 0-fact orphans fold into unique dominant cluster with guards."""
    from linguary.application.illustration_reference import _merge_zero_fact_orphan_clusters
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    # 1. Direct unit tests for _merge_zero_fact_orphan_clusters and all guards.
    mentions_by_id = {
        "m-dom-1": {"entity_kind": "person", "name": "Harry Potter", "alias_of_hint": None},
        "m-dom-2": {"entity_kind": "person", "name": "Harry", "alias_of_hint": None},
        "m-orphan-ok": {"entity_kind": "person", "name": "Harry", "alias_of_hint": None},
        "m-orphan-hint-ok": {"entity_kind": "person", "name": "Harry", "alias_of_hint": "Harry Potter"},
        "m-orphan-hint-bad": {"entity_kind": "person", "name": "Harry", "alias_of_hint": "James Potter"},
        "m-orphan-diff": {"entity_kind": "person", "name": "Harry", "alias_of_hint": None},
        "m-anon": {"entity_kind": "person", "name": "the boy", "alias_of_hint": None},
        "m-dom-anon": {"entity_kind": "person", "name": "the boy", "alias_of_hint": None},
        "m-john-a": {"entity_kind": "person", "name": "John", "alias_of_hint": None},
        "m-john-b": {"entity_kind": "person", "name": "John", "alias_of_hint": None},
        "m-john-orphan": {"entity_kind": "person", "name": "John", "alias_of_hint": None},
        "m-conflict-1": {"entity_kind": "person", "name": "Harry", "alias_of_hint": None},
        "m-conflict-2": {"entity_kind": "person", "name": "Harry", "alias_of_hint": None},
    }
    fact_counts = {"m-dom-1": 2, "m-dom-anon": 1, "m-john-a": 1, "m-john-b": 1}
    clusters = (
        ("m-dom-1", "m-dom-2"),
        ("m-orphan-ok",),
        ("m-orphan-hint-ok",),
        ("m-orphan-hint-bad",),
        ("m-orphan-diff",),
        ("m-anon",),
        ("m-dom-anon",),
        ("m-john-a",),
        ("m-john-b",),
        ("m-john-orphan",),
        ("m-conflict-1",),
        ("m-conflict-2",),
    )
    merged = _merge_zero_fact_orphan_clusters(
        clusters,
        mentions_by_id,
        fact_counts,
        diff_edges=[("m-dom-2", "m-orphan-diff"), ("m-conflict-1", "m-conflict-2")],
    )
    assert ("m-dom-1", "m-dom-2", "m-orphan-hint-ok", "m-orphan-ok") in merged
    assert ("m-orphan-hint-bad",) in merged
    assert ("m-orphan-diff",) in merged
    assert ("m-anon",) in merged
    assert ("m-john-orphan",) in merged
    assert ("m-conflict-1",) in merged and ("m-conflict-2",) in merged

    # 2. End-to-end reference test: short unique tokens ("Harry", "McGonagall") pre-merge while
    #    conflicting surname ("Dursley") stays unmerged; 0-fact orphan with ALIAS "unknown" folds
    #    into dominant cluster; ENTITY persists exact fact_count.
    alias_pairs_seen: list[tuple[str, str]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    text = str(blk["text"])
                    bid = str(blk["block_id"])
                    if "Harry Potter" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-hp-{bid}", "Harry Potter", "person", None,
                                TextEvidenceDTO(bid, text, "Harry Potter", 1),
                                IllustrationFormEvidenceDTO("human", "boy", "child", TextEvidenceDTO(bid, text, "Harry Potter", 1)),
                            )
                        )
                        facts.append(
                            IllustrationFactV2DTO(
                                f"f-hp-{bid}", f"m-hp-{bid}", "permanent",
                                "Чёрные волосы", "Untidy black hair", ("hair",), "set",
                                TextEvidenceDTO(bid, text, "untidy black hair", 1),
                            )
                        )
                    elif "Harry" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-h-{bid}", "Harry", "person", None,
                                TextEvidenceDTO(bid, text, "Harry", 1), None,
                            )
                        )
                    if "McGonagall" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-mcg-{bid}", "McGonagall", "person", None,
                                TextEvidenceDTO(bid, text, "McGonagall", 1), None,
                            )
                        )
                    if "Dursley" in text:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-dur-{bid}", "Dursley", "person", None,
                                TextEvidenceDTO(bid, text, "Dursley", 1), None,
                            )
                        )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            decisions = []
            for p in data["pairs"]:
                ln, rn = p["left"]["name"], p["right"]["name"]
                alias_pairs_seen.append((ln, rn))
                if {ln, rn} == {"Harry Potter", "Harry"}:
                    # First pair links Harry Potter + Harry; simulate second orphan getting "unknown" if paired.
                    verdict = "same_entity"
                else:
                    verdict = "different"
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], verdict, ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Slender boy", "design_assumption", (), "Силуэт"),),
            )
        raise AssertionError(req.kind)

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-0", "Chapter 1", [
                ("b0", "Harry Potter had untidy black hair while McGonagall watched Dursley."),
                ("b1", "Harry stepped forward while McGonagall nodded at Dursley."),
            ]),
            ("sec-1", "Chapter 2", [
                ("b2", "Harry opened the door as McGonagall greeted Dursley."),
            ]),
        ],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr1a-tokens",
    )
    with harness.uow.transaction() as tx:
        for cid, src, ru in (
            ("c-hp", "Harry Potter", "Гарри Поттер"),
            ("c-mcg", "Professor McGonagall", "Профессор Макгонагалл"),
            ("c-mr-d", "Mr Dursley", "Мистер Дурсль"),
            ("c-mrs-d", "Mrs Dursley", "Миссис Дурсль"),
        ):
            tx.glossary.save(
                TermConcept(
                    id=cid, book_id=harness.book_id, type=ConceptType.PERSON,
                    canonical_source_text=src, status=TermStatus.APPROVED,
                    variants=(TermVariant(concept_id=cid, language="ru", text=ru, status=TermStatus.APPROVED),),
                )
            )

    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    # Short unique tokens "Harry" and "McGonagall" pre-merged deterministically (no same-name ALIAS pairs);
    # conflicting surname "Dursley" (shared by Mr & Mrs Dursley) still went to ALIAS!
    assert not any(ln == rn == "Harry" for ln, rn in alias_pairs_seen)
    assert not any(ln == rn == "McGonagall" for ln, rn in alias_pairs_seen)
    assert any(ln == rn == "Dursley" for ln, rn in alias_pairs_seen)

    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.ENTITY)
        payloads = [item.raw_payload() for item in entities]
        hp = [p for p in payloads if p["canonical_name"] == "Harry Potter"]
        assert len(hp) == 1
        assert hp[0]["mention_count"] == 3
        assert hp[0]["fact_count"] == 1
        mcg = [p for p in payloads if p["canonical_name"] == "McGonagall"]
        assert len(mcg) == 1
        assert mcg[0]["mention_count"] == 3
        assert mcg[0]["fact_count"] == 0
        assert sum(1 for p in payloads if p["canonical_name"] == "Dursley") == 3


def test_card_inputs_skips_set_fact_with_filtered_description_and_preserves_clear() -> None:
    """Set facts whose descriptions leak a proper name fall back to an earlier safe set while preserving clear."""
    from linguary.application.illustration_reference import _card_inputs

    entity = {
        "canonical_name": "Harry Potter",
        "aliases": ["Harry", "boy"],
        "forms": [
            {
                "form_key": "fk-infant",
                "family": "human",
                "form_class_en": "boy",
                "age_band": "infant",
                "known_at_position_key": "000001:000010:00000050",
            }
        ],
    }
    facts = [
        {
            "fact_id": "f-earlier-safe",
            "temporal_scope": "permanent",
            "form_key": "fk-infant",
            "position_key": "000001:000002:00000010",
            "slots": ["silhouette"],
            "operation": "set",
            "description_en": "Compact infant build",
        },
        {
            "fact_id": "f-leaks-proper-name",
            "temporal_scope": "permanent",
            "form_key": "fk-infant",
            "position_key": "000001:000005:00000020",
            "slots": ["silhouette"],
            "operation": "set",
            "description_en": "Harry's small build.",
        },
        {
            "fact_id": "f-clear-headwear",
            "temporal_scope": "permanent",
            "form_key": "fk-infant",
            "position_key": "000001:000006:00000030",
            "slots": ["headwear"],
            "operation": "clear",
            "description_en": "No hat on Harry",
        },
    ]

    result = _card_inputs(entity, facts, "ink_watercolor")
    assert len(result) == 1
    _cutoff, request_input, fact_aliases = result[0]
    by_slot = {tuple(f["slots"]): f for f in request_input["facts"]}

    # Common noun form_class_en is preserved even when "boy" is an alias.
    assert request_input["form_class_en"] == "boy"

    # Filtered set fact is skipped so the earlier safe permanent fact for silhouette still applies.
    assert ("silhouette",) in by_slot
    assert by_slot[("silhouette",)]["description_en"] == "Compact infant build"
    assert fact_aliases[by_slot[("silhouette",)]["fact_id"]] == "f-earlier-safe"

    # Latest clear fact without a safe description is preserved to block assumptions on that slot.
    assert ("headwear",) in by_slot
    assert by_slot[("headwear",)]["operation"] == "clear"
    assert "description_en" not in by_slot[("headwear",)]


def test_card_forbidden_names_allows_common_nouns_and_protects_proper_names(tmp_path: Path) -> None:
    """Common nouns in any case pass both card input and validation; proper names stay protected everywhere."""
    from datetime import UTC, datetime

    from linguary.application.illustration_reference import (
        _card_inputs,
        _is_anonymous_person_descriptor,
    )
    from linguary.domain.illustrations import IllustrationScope

    entity = {
        "canonical_name": "Harry Potter",
        "aliases": [
            "boy", "Boy", "BOY", "the boy", "giant", "Giant", "the giant",
            "tabby cat", "black cat", "white owl", "the tall bearded man",
            "the boy Harry", "giant Hagrid", "harry", "hagrid", "dumbledore", "boy in glasses",
            "Mr Brown", "Mrs White",
        ],
        "glossary_translation_ru": "юный Гарри",
        "alias_translations_ru": {"boy": "Мальчик", "giant": "Великан"},
        "forms": [
            {
                "form_key": "fk-child",
                "family": "human",
                "form_class_en": "boy",
                "age_band": "child",
                "known_at_position_key": "000001:000010:00000050",
            },
            {
                "form_key": "fk-cat",
                "family": "nonhuman",
                "form_class_en": "tabby cat",
                "age_band": None,
                "known_at_position_key": "000001:000010:00000050",
            },
            {
                "form_key": "fk-leaked-class",
                "family": "human",
                "form_class_en": "harry boy",
                "age_band": "child",
                "known_at_position_key": "000001:000010:00000050",
            },
        ],
    }
    facts = [
        {
            "fact_id": "f-common-boy", "temporal_scope": "permanent", "form_key": "fk-child",
            "position_key": "000001:000002:00000010", "slots": ["silhouette"], "operation": "set",
            "description_en": "Little boy with giant boots",
        },
        {
            "fact_id": "f-glasses", "temporal_scope": "permanent", "form_key": "fk-child",
            "position_key": "000001:000003:00000010", "slots": ["accessory"], "operation": "set",
            "description_en": "Round glasses",
        },
        {
            "fact_id": "f-brown-coat", "temporal_scope": "permanent", "form_key": "fk-child",
            "position_key": "000001:000004:00000010", "slots": ["upper"], "operation": "set",
            "description_en": "Brown wool coat",
        },
        {
            "fact_id": "f-leaks-lower", "temporal_scope": "permanent", "form_key": "fk-child",
            "position_key": "000001:000005:00000010", "slots": ["hair"], "operation": "set",
            "description_en": "Untidy harry hair",
        },
        {
            "fact_id": "f-tabby-cat", "temporal_scope": "permanent", "form_key": "fk-cat",
            "position_key": "000001:000002:00000010", "slots": ["surface"], "operation": "set",
            "description_en": "Small tabby cat",
        },
        {
            "fact_id": "f-black-cat", "temporal_scope": "permanent", "form_key": "fk-cat",
            "position_key": "000001:000003:00000010", "slots": ["silhouette"], "operation": "set",
            "description_en": "Black cat posture",
        },
        {
            "fact_id": "f-leaks-compound", "temporal_scope": "permanent", "form_key": "fk-child",
            "position_key": "000001:000006:00000010", "slots": ["face"], "operation": "set",
            "description_en": "Beard like hagrid",
        },
    ]
    by_form = {req["form_key"]: req for _, req, _ in _card_inputs(entity, facts, "ink_watercolor")}
    assert by_form["fk-child"]["form_class_en"] == "boy"
    assert by_form["fk-cat"]["form_class_en"] == "tabby cat"
    assert by_form["fk-leaked-class"]["form_class_en"] is None
    kept_slots = {tuple(f["slots"]): f["description_en"] for f in by_form["fk-child"]["facts"]}
    assert kept_slots == {
        ("silhouette",): "Little boy with giant boots",
        ("accessory",): "Round glasses",
        ("upper",): "Brown wool coat",
    }
    cat_slots = {tuple(f["slots"]): f["description_en"] for f in by_form["fk-cat"]["facts"]}
    assert cat_slots == {
        ("surface",): "Small tabby cat",
        ("silhouette",): "Black cat posture",
    }

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Chapter 1", [("b0", "A quiet street.")])],
        handler=lambda _req: None,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
    )
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)
    now = datetime.now(UTC)
    scope = IllustrationScope(
        id="scope-names", generation_id="gen-1", parent_scope_id=None, stage=IllustrationScopeStage.DESIGN,
        scope_key="card:ent-1:fk-child", section_id=None, section_order=None, section_title=None, task_id=None,
        input_sha256="sha-in", state=IllustrationScopeState.RUNNING, reason_code=None, attempt_id=None,
        output_sha256=None, payload=None, created_at=now, updated_at=now,
        summary={
            "entity_id": "ent-1",
            "entity_names": [
                "boy", "Boy", "giant", "Giant", "мальчик", "Мальчик", "Великан",
                "tabby cat", "black cat", "white owl", "the tall bearded man",
                "harry potter", "dumbledore", "гарри", "the boy Harry", "giant Hagrid",
                "мальчик Гарри", "юный Гарри", "Mara the keeper", "Mr Brown", "Mrs White",
            ],
            "style": "ink_watercolor",
            "design_cutoff_position_key": "000001:000010:00000050",
            "fact_aliases": {},
            "request_input": {
                "form_key": "fk-child", "family": "human", "form_class_en": "boy",
                "age_band": "child", "style": "ink_watercolor", "facts": [],
            },
        },
    )
    assert ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-child",
            (
                IllustrationVisualPartDTO(("silhouette",), "Small tabby cat beside white owl", "design_assumption", (), "Силуэт мальчика и великана"),
                IllustrationVisualPartDTO(("surface",), "Black cat fur and striped coat", "design_assumption", (), "Полосатая шерсть"),
            ),
        ),
    ).ok
    for bad_desc, bad_ru in (
        ("harry with dark hair", "Облик"),
        ("Harry Potter with dark hair", "Облик"),
        ("dumbledore beard", "Облик"),
        ("hagrid beard", "Облик"),
        ("Mara smiles", "Облик"),
        ("Mr Brown coat", "Облик"),
        ("Mrs White shawl", "Облик"),
        ("Compact frame", "Облик гарри"),
    ):
        assert not ref._validate_card(
            scope,
            IllustrationDesignV2Response(
                "fk-child",
                (IllustrationVisualPartDTO(("silhouette",), bad_desc, "design_assumption", (), bad_ru),),
            ),
        ).ok

    # Standalone color surname stays blocked while multi-token "black cat" does not.
    surname_summary = {**scope.summary, "entity_names": ["Black", "Brown"]}
    assert not ref._validate_card(
        surname_summary,
        IllustrationDesignV2Response(
            "fk-child",
            (IllustrationVisualPartDTO(("silhouette",), "Black figure", "design_assumption", (), "Силуэт"),),
        ),
    ).ok

    # Non-collection summary["entity_names"] (None or bare str) must not crash or iterate characters.
    for bad_names_field in (None, "Harry"):
        odd_summary = {**scope.summary, "entity_names": bad_names_field}
        assert ref._validate_card(
            odd_summary,
            IllustrationDesignV2Response(
                "fk-child",
                (IllustrationVisualPartDTO(("silhouette",), "Compact silhouette", "design_assumption", (), "Силуэт"),),
            ),
        ).ok

    # ALIAS anonymous-mention heuristic keeps its case-based contract untouched.
    assert _is_anonymous_person_descriptor("the boy") is True
    assert _is_anonymous_person_descriptor("Boy") is False
    assert _is_anonymous_person_descriptor("Harry") is False


def test_card_inputs_unsafe_late_set_excludes_earlier_clear_and_keeps_garment_atomicity() -> None:
    """An unusable late set skips its text and suppresses earlier clears on overlapping slots atomically."""
    from linguary.application.illustration_reference import _card_inputs

    entity = {
        "canonical_name": "Harry Potter",
        "aliases": ["Harry"],
        "forms": [{
            "form_key": "fk-1", "family": "human", "form_class_en": "boy",
            "age_band": "child", "known_at_position_key": "000001:000099:00000000",
        }],
    }
    # Case 1: earlier clear(headwear) + later unsafe set(headwear); earlier set+clear+unsafe set on hair;
    # too-long and empty late sets fall back to earlier safe sets; actual latest clear on mark stays.
    facts = [
        {"fact_id": "h-clear", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["headwear"], "operation": "clear", "description_en": "No hat"},
        {"fact_id": "h-unsafe-set", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["headwear"], "operation": "set", "description_en": "Harry's pointed hat"},
        {"fact_id": "hair-old", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["hair"], "operation": "set", "description_en": "Short dark hair"},
        {"fact_id": "hair-clear", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["hair"], "operation": "clear", "description_en": "Shaved head"},
        {"fact_id": "hair-unsafe-set", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000003:00000000", "slots": ["hair"], "operation": "set", "description_en": "Harry's messy hair"},
        {"fact_id": "sil-safe", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["silhouette"], "operation": "set", "description_en": "Slender frame"},
        {"fact_id": "sil-long", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["silhouette"], "operation": "set", "description_en": "x" * 125},
        {"fact_id": "face-safe", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["face"], "operation": "set", "description_en": "Oval face"},
        {"fact_id": "face-empty", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["face"], "operation": "set", "description_en": "   "},
        {"fact_id": "mark-set", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["mark"], "operation": "set", "description_en": "Thin scar"},
        {"fact_id": "mark-clear", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["mark"], "operation": "clear", "description_en": "No visible mark"},
        # Two-slot clear(["upper", "lower"]) suppressed atomically by later unsafe set(["upper"]).
        {"fact_id": "garment-clear", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["upper", "lower"], "operation": "clear", "description_en": "No robe"},
        {"fact_id": "upper-unsafe", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["upper"], "operation": "set", "description_en": "Harry's tunic"},
    ]
    _, req, aliases = _card_inputs(entity, facts, "ink_watercolor")[0]
    by_slot = {tuple(f["slots"]): f for f in req["facts"]}
    assert ("headwear",) not in by_slot
    assert ("hair",) not in by_slot
    assert ("upper", "lower") not in by_slot and ("upper",) not in by_slot and ("lower",) not in by_slot
    assert by_slot[("silhouette",)]["description_en"] == "Slender frame"
    assert by_slot[("face",)]["description_en"] == "Oval face"
    assert by_slot[("mark",)]["operation"] == "clear"
    assert aliases[by_slot[("mark",)]["fact_id"]] == "mark-clear"

    # Case 2: earlier safe two-slot garment set stays atomic when later single-slot set is unsafe,
    # and is suppressed atomically when later single-slot clear is latest.
    safe_robe_facts = [
        {"fact_id": "robe-safe", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000001:00000000", "slots": ["upper", "lower"], "operation": "set", "description_en": "Long dark robe"},
        {"fact_id": "upper-unsafe", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["upper"], "operation": "set", "description_en": "Harry's vest"},
    ]
    _, req_robe, _ = _card_inputs(entity, safe_robe_facts, "ink_watercolor")[0]
    assert [tuple(f["slots"]) for f in req_robe["facts"]] == [("upper", "lower")]

    cleared_robe_facts = [
        safe_robe_facts[0],
        {"fact_id": "upper-clear", "temporal_scope": "permanent", "form_key": "fk-1",
         "position_key": "000001:000002:00000000", "slots": ["upper"], "operation": "clear", "description_en": "No coat"},
    ]
    _, req_cleared, _ = _card_inputs(entity, cleared_robe_facts, "ink_watercolor")[0]
    assert [(tuple(f["slots"]), f["operation"]) for f in req_cleared["facts"]] == [(("upper",), "clear")]


def test_validate_card_unblocks_persisted_descriptionless_set_fact_while_guarding_clear(
    tmp_path: Path,
) -> None:
    """Legacy description-less set rejects source_fact, allows design_assumption, guards clear, and validates DB dicts."""
    from datetime import UTC, datetime

    from linguary.domain.illustrations import IllustrationScope

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Chapter 1", [("b0", "A quiet street.")])],
        handler=lambda _req: None,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
    )
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)
    now = datetime.now(UTC)

    def _make_scope(*, style: str, extra_facts: list[dict[str, Any]] | None = None) -> IllustrationScope:
        facts = [
            {"fact_id": "f1", "slots": ["silhouette"], "operation": "set"},
            {"fact_id": "f2", "slots": ["headwear"], "operation": "clear"},
            *(extra_facts or ()),
        ]
        aliases = {
            "f1": "extract:p0001::f_harry_silhouette",
            "f2": "extract:p0001::f_no_hat",
            **{f["fact_id"]: f"extract:p0001::{f['fact_id']}" for f in (extra_facts or ())},
        }
        return IllustrationScope(
            id="scope-legacy-card", generation_id="gen-1", parent_scope_id=None,
            stage=IllustrationScopeStage.DESIGN, scope_key="card:ent-1:fk-infant",
            section_id=None, section_order=None, section_title=None, task_id=None,
            input_sha256="sha-in", state=IllustrationScopeState.RUNNING, reason_code=None,
            attempt_id=None, output_sha256=None, payload=None, created_at=now, updated_at=now,
            summary={
                "entity_id": "ent-1",
                "entity_names": ["Harry Potter", "boy"],
                "style": style,
                "design_cutoff_position_key": "000001:000010:00000050",
                "fact_aliases": aliases,
                "request_input": {
                    "form_key": "fk-infant", "family": "human", "form_class_en": None,
                    "age_band": "infant", "style": style, "facts": facts,
                },
            },
        )

    scope = _make_scope(
        style="ink_watercolor",
        extra_facts=[{"fact_id": "f3", "slots": ["face"], "operation": "set", "description_en": "Bright green eyes"}],
    )
    eye_part = IllustrationVisualPartDTO(("face",), "Bright green eyes", "source_fact", ("f3",), None)

    # Regression #1 fix: source_fact referencing legacy description-less set fact MUST be rejected.
    res_source = ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (
                IllustrationVisualPartDTO(("silhouette",), "Huge broad frame", "source_fact", ("f1",), None),
                eye_part,
            ),
        ),
    )
    assert not res_source.ok

    # Design assumption on that legacy slot is accepted without fact reference while required f3 stays verbatim.
    res_assumption = ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (
                IllustrationVisualPartDTO(("silhouette",), "Small boy proportions.", "design_assumption", (), "Пропорции младенца"),
                eye_part,
            ),
        ),
    )
    assert res_assumption.ok and res_assumption.payload is not None

    # Verbatim check still rejects paraphrased source_fact in ink_watercolor.
    assert not ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (IllustrationVisualPartDTO(("face",), "Vivid emerald eyes", "source_fact", ("f3",), None),),
        ),
    ).ok

    # Monochrome palette rewrite exception still applies to chromatic facts, while monochrome facts stay verbatim.
    mono_scope = _make_scope(
        style="monochrome_ink",
        extra_facts=[
            {"fact_id": "f3", "slots": ["face"], "operation": "set", "description_en": "Bright green eyes"},
            {"fact_id": "f4", "slots": ["hair"], "operation": "set", "description_en": "Untidy dark hair"},
        ],
    )
    assert ref._validate_card(
        mono_scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (
                IllustrationVisualPartDTO(("hair",), "Untidy dark hair", "source_fact", ("f4",), None),
                IllustrationVisualPartDTO(("face",), "Bright intense eyes", "source_fact", ("f3",), None),
            ),
        ),
    ).ok
    assert not ref._validate_card(
        mono_scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (
                IllustrationVisualPartDTO(("hair",), "Messy dark hair", "source_fact", ("f4",), None),
                IllustrationVisualPartDTO(("face",), "Bright intense eyes", "source_fact", ("f3",), None),
            ),
        ),
    ).ok

    # Clear fact slot remains strictly forbidden for both design_assumption and source_fact.
    assert not ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (eye_part, IllustrationVisualPartDTO(("headwear",), "Cloth cap", "design_assumption", (), "Шапочка")),
        ),
    ).ok
    assert not ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-infant",
            (eye_part, IllustrationVisualPartDTO(("headwear",), "Bare head", "source_fact", ("f2",), None)),
        ),
    ).ok

    # Direct DTO contract checks (without Pydantic schema): empty fact_ids, invalid origin/assumption/slots/len.
    for bad_part in (
        IllustrationVisualPartDTO(("silhouette",), "Compact frame", "source_fact", (), None),
        IllustrationVisualPartDTO(("face",), "Bright green eyes", "source_fact", ("f3",), "Лишнее"),
        IllustrationVisualPartDTO(("silhouette",), "Compact frame", "design_assumption", ("f1",), "Пояснение"),
        IllustrationVisualPartDTO(("silhouette",), "Compact frame", "design_assumption", (), None),
        IllustrationVisualPartDTO(("hair", "face"), "Combined slot", "design_assumption", (), "Пояснение"),  # type: ignore[arg-type]
        IllustrationVisualPartDTO(("silhouette",), " " + ("x" * 120), "design_assumption", (), "Пояснение"),
        IllustrationVisualPartDTO(("silhouette",), "Compact frame", "design_assumption", (), " " + ("а" * 600)),
    ):
        parts = (bad_part,) if bad_part.slots == ("face",) else (eye_part, bad_part)
        assert not ref._validate_card(scope, IllustrationDesignV2Response("fk-infant", parts)).ok

    # Both clean and legacy anchors remain reusable, with the clean anchor returned.
    persisted = dict(res_assumption.payload)
    clean_anchor = "Small boy proportions, Bright green eyes."
    assert persisted["visual_anchor_en"] == clean_anchor
    assert ref._validate_card(scope, persisted).ok
    reused = ref._validate_card(
        scope, {**persisted, "visual_anchor_en": "Small boy proportions., Bright green eyes."},
    )
    assert reused.ok and reused.payload is not None
    assert reused.payload["visual_anchor_en"] == clean_anchor
    assert reused.payload["parts"] == persisted["parts"]
    assert not ref._validate_card(scope, {**persisted, "schema_version": 2.0}).ok
    bad_persisted_empty_fids = {
        **persisted,
        "parts": [
            {"slots": ["silhouette"], "description_en": "Compact frame", "origin": "source_fact", "fact_ids": [], "assumption_ru": None},
            persisted["parts"][1],
        ],
    }
    assert not ref._validate_card(scope, bad_persisted_empty_fids).ok
    bad_persisted_legacy_ref = {
        **persisted,
        "parts": [
            {"slots": ["silhouette"], "description_en": "Huge frame", "origin": "source_fact", "fact_ids": ["extract:p0001::f_harry_silhouette"], "assumption_ru": None},
            persisted["parts"][1],
        ],
    }
    assert not ref._validate_card(scope, bad_persisted_legacy_ref).ok
    assert not ref._validate_card(scope, {**persisted, "visual_anchor_en": "Tampered."}).ok


def test_mr2_person_glossary_index_uses_verified_narrative_candidates_with_term_priority_and_ambiguity_guards() -> None:
    """MR 2: verified narrative PERSON candidates supplement TermConcept, approved wins, ambiguous surnames/hints stay unmerged."""
    from linguary.application.illustration_reference import (
        _build_person_glossary_index,
        _deterministic_v2_person_merges,
    )
    from linguary.application.illustration_source import SectionManifestEntry
    from linguary.application.llm_dto import GlossaryCandidateResponse, NarrativeAnalysisResponse
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    term_concepts = [
        TermConcept(
            id="c-hp", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Harry Potter",
            status=TermStatus.APPROVED, variants=(TermVariant("c-hp", "ru", "Гарри Поттер", status=TermStatus.APPROVED),),
        ),
        TermConcept(
            id="c-mcg", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Professor McGonagall",
            status=TermStatus.APPROVED, variants=(TermVariant("c-mcg", "ru", "Профессор Макгонагалл", status=TermStatus.APPROVED),),
        ),
        TermConcept(
            id="c-mr-d", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mr. Dursley",
            status=TermStatus.APPROVED, variants=(TermVariant("c-mr-d", "ru", "Мистер Дурсль", status=TermStatus.APPROVED),),
        ),
        TermConcept(
            id="c-mrs-d", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mrs. Dursley",
            status=TermStatus.APPROVED, variants=(TermVariant("c-mrs-d", "ru", "Миссис Дурсль", status=TermStatus.APPROVED),),
        ),
        TermConcept(
            id="c-muggle", book_id="b1", type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text="Muggle",
            status=TermStatus.APPROVED, variants=(TermVariant("c-muggle", "ru", "Магл", status=TermStatus.APPROVED),),
        ),
    ]
    candidates = (
        GlossaryCandidateResponse("Harry", ConceptType.PERSON, "Гарри", 0.9, False),
        GlossaryCandidateResponse("Harry Potter", ConceptType.TERM, "Гарри Поттер", 0.9, False),  # approved PERSON TermConcept wins!
        GlossaryCandidateResponse("Minerva McGonagall", ConceptType.PERSON, "Минерва Макгонагалл", 0.9, False),
        GlossaryCandidateResponse("McGonagall", ConceptType.PERSON, "Макгонагалл", 0.9, False),
        GlossaryCandidateResponse("Albus Dumbledore", ConceptType.PERSON, "Альбус Дамблдор", 0.9, False),
        GlossaryCandidateResponse("Professor Dumbledore", ConceptType.PERSON, "Профессор Дамблдор", 0.9, False),
        GlossaryCandidateResponse("Dumbledore", ConceptType.PERSON, "Дамблдор", 0.9, False),
        GlossaryCandidateResponse("Vernon Dursley", ConceptType.PERSON, "Вернон Дурсль", 0.9, False),
        GlossaryCandidateResponse("Uncle Vernon", ConceptType.PERSON, "Дядя Вернон", 0.9, False),
        GlossaryCandidateResponse("Petunia Dursley", ConceptType.PERSON, "Петуния Дурсль", 0.9, False),
        GlossaryCandidateResponse("Aunt Petunia", ConceptType.PERSON, "Тётя Петуния", 0.9, False),
        GlossaryCandidateResponse("Dudley Dursley", ConceptType.PERSON, "Дадли Дурсль", 0.9, False),
        GlossaryCandidateResponse("Garrick Ollivander", ConceptType.PERSON, "Гаррик Олливандер", 0.9, False),
        GlossaryCandidateResponse("Mr. Ollivander", ConceptType.PERSON, "Мистер Олливандер", 0.9, False),
        GlossaryCandidateResponse("Muggle", ConceptType.PERSON, "Магл", 0.9, False),  # overridden by approved FICTIONAL_CONCEPT!
        GlossaryCandidateResponse("the boy", ConceptType.PERSON, "мальчик", 0.9, False),  # generic ignored!
    )
    entries = (
        SectionManifestEntry(
            section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
            narrative=NarrativeAnalysisResponse("Style", "Summary", glossary_candidates=candidates),
        ),
    )
    mentions = [
        {"mention_key": "m-hp1", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(0, 1, 0)},
        {"mention_key": "m-hp2", "name": "Harry", "entity_kind": "person", "alias_of_hint": "Harry Potter", "position_key": format_position_key(0, 2, 0)},
        {"mention_key": "m-hp-bad", "name": "Harry", "entity_kind": "person", "alias_of_hint": "James Potter", "position_key": format_position_key(0, 3, 0)},
        {"mention_key": "m-mcg1", "name": "Minerva McGonagall", "entity_kind": "person", "position_key": format_position_key(0, 4, 0)},
        {"mention_key": "m-mcg2", "name": "Professor McGonagall", "entity_kind": "person", "position_key": format_position_key(0, 5, 0)},
        {"mention_key": "m-mcg3", "name": "Prof. McGonagall", "entity_kind": "person", "position_key": format_position_key(0, 6, 0)},
        {"mention_key": "m-mcg4", "name": "McGonagall", "entity_kind": "person", "position_key": format_position_key(0, 7, 0)},
        {"mention_key": "m-d1", "name": "Albus Dumbledore", "entity_kind": "person", "position_key": format_position_key(0, 8, 0)},
        {"mention_key": "m-d2", "name": "Professor Dumbledore", "entity_kind": "person", "position_key": format_position_key(0, 9, 0)},
        {"mention_key": "m-d3", "name": "Dumbledore", "entity_kind": "person", "position_key": format_position_key(0, 10, 0)},
        {"mention_key": "m-uv1", "name": "Vernon Dursley", "entity_kind": "person", "position_key": format_position_key(0, 11, 0)},
        {"mention_key": "m-uv2", "name": "Uncle Vernon", "entity_kind": "person", "position_key": format_position_key(0, 12, 0)},
        {"mention_key": "m-mr1", "name": "Mr. Dursley", "entity_kind": "person", "position_key": format_position_key(0, 13, 0)},
        {"mention_key": "m-mr2", "name": "Mr Dursley", "entity_kind": "person", "position_key": format_position_key(1, 1, 0)},
        {"mention_key": "m-mrs1", "name": "Mrs. Dursley", "entity_kind": "person", "position_key": format_position_key(0, 14, 0)},
        {"mention_key": "m-mrs2", "name": "Mrs Dursley", "entity_kind": "person", "position_key": format_position_key(1, 2, 0)},
        {"mention_key": "m-dur1", "name": "Dursley", "entity_kind": "person", "position_key": format_position_key(0, 15, 0)},
        {"mention_key": "m-dur2", "name": "Dursley", "entity_kind": "person", "position_key": format_position_key(1, 3, 0)},
        {"mention_key": "m-ol1", "name": "Garrick Ollivander", "entity_kind": "person", "position_key": format_position_key(0, 16, 0)},
        {"mention_key": "m-ol2", "name": "Mr. Ollivander", "entity_kind": "person", "position_key": format_position_key(0, 17, 0)},
        {"mention_key": "m-mug1", "name": "Muggle", "entity_kind": "person", "position_key": format_position_key(0, 18, 0)},
        {"mention_key": "m-mug2", "name": "Muggle", "entity_kind": "person", "position_key": format_position_key(1, 4, 0)},
    ]

    p_links, p_amb, p_amb_stripped, p_tok = _build_person_glossary_index(term_concepts, entries, mentions)
    # Approved TermConcept ID takes priority for consolidated McGonagall and Harry Potter.
    assert p_links["harry potter"] == p_links["harry"] == "c-hp"
    assert p_links["minerva mcgonagall"] == p_links["professor mcgonagall"] == p_links["mcgonagall"] == "c-mcg"
    # Household title Mr. Ollivander NEVER merges into Garrick Ollivander (and makes bare Ollivander ambiguous);
    # Uncle Vernon (given name) DOES link to Vernon Dursley.
    assert p_links["mr ollivander"] != p_links["garrick ollivander"]
    assert "ollivander" in p_amb and "ollivander" not in p_links and p_links["garrick"] == p_links["garrick ollivander"]
    assert p_links["uncle vernon"] == p_links["vernon dursley"]
    # Shared surname Dursley keeps Mr. Dursley != Mrs. Dursley != Vernon Dursley, and bare Dursley stays ambiguous.
    assert p_links["mr dursley"] == "c-mr-d" and p_links["mrs dursley"] == "c-mrs-d"
    assert p_links["mr dursley"] != p_links["vernon dursley"]
    assert "dursley" in p_amb and "dursley" not in p_links
    assert "muggle" not in p_links and "the boy" not in p_links

    anchors, _edges = _deterministic_v2_person_merges(
        mentions,
        glossary_links=p_links,
        ambiguous_glossary_keys=p_amb,
        ambiguous_stripped=p_amb_stripped,
        person_token_concepts=p_tok,
    )
    # Consolidated groups share one anchor; conflicting hint / bare Dursley / Mr. Ollivander / Muggle stay unmerged.
    assert anchors["m-hp1"] == anchors["m-hp2"] and "m-hp-bad" not in anchors
    assert len({anchors[k] for k in ("m-mcg1", "m-mcg2", "m-mcg3", "m-mcg4")}) == 1
    assert len({anchors[k] for k in ("m-d1", "m-d2", "m-d3")}) == 1
    assert anchors["m-uv1"] == anchors["m-uv2"]
    assert "m-ol1" not in anchors and "m-ol2" not in anchors
    assert anchors["m-mr1"] == anchors["m-mr2"] and anchors["m-mrs1"] == anchors["m-mrs2"]
    assert anchors["m-mr1"] != anchors["m-mrs1"] and anchors["m-mr1"] != anchors["m-uv1"]
    assert "m-dur1" not in anchors and "m-dur2" not in anchors
    assert "m-mug1" not in anchors and "m-mug2" not in anchors

    # Blocker #1 regression: household/marital/gendered/kinship-surname titles MUST NEVER falsely merge distinct family members.
    from linguary.application.illustration_reference import _resolve_person_concept

    for full_name, titled_other, bare_surname, bare_given in (
        ("Harry Potter", "Mrs. Potter", "Potter", "Harry"),
        ("Draco Malfoy", "Mr. Malfoy", "Malfoy", "Draco"),
        ("Vernon Dursley", "Mrs. Dursley", "Dursley", "Vernon"),
        ("Hermione Granger", "Mrs. Granger", "Granger", "Hermione"),
        ("Vernon Dursley", "Uncle Dursley", "Dursley", "Vernon"),
    ):
        for with_candidates in (True, False):
            pair_tc = [
                TermConcept(
                    id="c-full", book_id="b1", type=ConceptType.PERSON, canonical_source_text=full_name,
                    status=TermStatus.APPROVED, variants=(TermVariant("c-full", "ru", full_name, status=TermStatus.APPROVED),),
                )
            ]
            pair_entries = (
                SectionManifestEntry(
                    section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
                    narrative=NarrativeAnalysisResponse("Style", "Summary", glossary_candidates=(
                        GlossaryCandidateResponse(full_name, ConceptType.PERSON, full_name, 0.9, False),
                        GlossaryCandidateResponse(titled_other, ConceptType.PERSON, titled_other, 0.9, False),
                    )),
                ),
            ) if with_candidates else ()
            pair_mentions = [
                {"mention_key": "m-full", "name": full_name, "entity_kind": "person"},
                {"mention_key": "m-other", "name": titled_other, "entity_kind": "person"},
                {"mention_key": "m-sur", "name": bare_surname, "entity_kind": "person"},
                {"mention_key": "m-giv", "name": bare_given, "entity_kind": "person"},
            ]
            fl, fa, fas, ft = _build_person_glossary_index(pair_tc, pair_entries, pair_mentions)
            fanc, _ = _deterministic_v2_person_merges(
                pair_mentions, glossary_links=fl, ambiguous_glossary_keys=fa, ambiguous_stripped=fas, person_token_concepts=ft,
            )
            assert fanc.get("m-full") != fanc.get("m-other") or "m-other" not in fanc, (full_name, titled_other, with_candidates)
            assert "m-sur" not in fanc, (full_name, titled_other, bare_surname, with_candidates)
            assert fanc["m-full"] == fanc["m-giv"], (full_name, titled_other, bare_given, with_candidates)
            # Direct resolution without seeing `titled_other` in mentions must also refuse to merge.
            dl, da, das, dt = _build_person_glossary_index(pair_tc, (), ())
            assert _resolve_person_concept(
                titled_other, glossary_links=dl, ambiguous_glossary_keys=da, ambiguous_stripped=das, person_token_concepts=dt,
            ) is None

    # Macbeth + Lady Macbeth (and Lord Macbeth + Lady Macbeth) stay distinct; Lord Voldemort <-> Voldemort consolidates.
    mac_tc = [TermConcept(id="c-mac", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Macbeth", status=TermStatus.APPROVED)]
    mac_mentions = [
        {"mention_key": "m-mac", "name": "Macbeth", "entity_kind": "person"},
        {"mention_key": "m-lady", "name": "Lady Macbeth", "entity_kind": "person"},
    ]
    ml, ma, mas, mt = _build_person_glossary_index(mac_tc, (), mac_mentions)
    manc, _ = _deterministic_v2_person_merges(mac_mentions, glossary_links=ml, ambiguous_glossary_keys=ma, ambiguous_stripped=mas, person_token_concepts=mt)
    assert not manc

    lm_tc = [
        TermConcept(id="c-lord", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Lord Macbeth", status=TermStatus.APPROVED),
        TermConcept(id="c-lady", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Lady Macbeth", status=TermStatus.APPROVED),
    ]
    lm_mentions = [
        {"mention_key": "m-lord", "name": "Lord Macbeth", "entity_kind": "person"},
        {"mention_key": "m-lady", "name": "Lady Macbeth", "entity_kind": "person"},
        {"mention_key": "m-bare", "name": "Macbeth", "entity_kind": "person"},
    ]
    lml, lma, lmas, lmt = _build_person_glossary_index(lm_tc, (), lm_mentions)
    lmanc, _ = _deterministic_v2_person_merges(lm_mentions, glossary_links=lml, ambiguous_glossary_keys=lma, ambiguous_stripped=lmas, person_token_concepts=lmt)
    assert not lmanc

    vol_entries = (
        SectionManifestEntry(
            section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
            narrative=NarrativeAnalysisResponse("Style", "Summary", glossary_candidates=(
                GlossaryCandidateResponse("Lord Voldemort", ConceptType.PERSON, "Лорд Волан-де-Морт", 0.9, False),
                GlossaryCandidateResponse("Voldemort", ConceptType.PERSON, "Волан-де-Морт", 0.9, False),
            )),
        ),
    )
    vol_mentions = [
        {"mention_key": "v1", "name": "Lord Voldemort", "entity_kind": "person"},
        {"mention_key": "v2", "name": "Voldemort", "entity_kind": "person"},
    ]
    vl, va, vas, vt = _build_person_glossary_index((), vol_entries, vol_mentions)
    vanc, _ = _deterministic_v2_person_merges(vol_mentions, glossary_links=vl, ambiguous_glossary_keys=va, ambiguous_stripped=vas, person_token_concepts=vt)
    assert vanc["v1"] == vanc["v2"]

    # Important #4: possessives ("Harry's mother"), initials ("Mr. H. Potter"), middle names
    # ("Albus Percival Wulfric Brian Dumbledore" vs "Aberforth Dumbledore"), and ё/е ("Семён Иванов"/"Семен").
    edge_tc = [
        TermConcept(id="c-hp", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Harry Potter", status=TermStatus.APPROVED),
        TermConcept(id="c-ad", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Albus Dumbledore", status=TermStatus.APPROVED),
        TermConcept(id="c-sem", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Семён Иванов", status=TermStatus.APPROVED),
    ]
    edge_entries = (
        SectionManifestEntry(
            section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
            narrative=NarrativeAnalysisResponse("Style", "Summary", glossary_candidates=(
                GlossaryCandidateResponse("Aberforth Dumbledore", ConceptType.PERSON, "Аберфорт Дамблдор", 0.9, False),
            )),
        ),
    )
    edge_mentions = [
        {"mention_key": "hp1", "name": "Harry Potter", "entity_kind": "person"},
        {"mention_key": "hp2", "name": "Harry", "entity_kind": "person"},
        {"mention_key": "hp3", "name": "Potter", "entity_kind": "person"},
        {"mention_key": "hm", "name": "Harry's mother", "entity_kind": "person"},
        {"mention_key": "mhp", "name": "Mr. H. Potter", "entity_kind": "person"},
        {"mention_key": "ad1", "name": "Albus Dumbledore", "entity_kind": "person"},
        {"mention_key": "ad2", "name": "Albus Percival Wulfric Brian Dumbledore", "entity_kind": "person"},
        {"mention_key": "ab1", "name": "Aberforth Dumbledore", "entity_kind": "person"},
        {"mention_key": "du1", "name": "Dumbledore", "entity_kind": "person"},
        {"mention_key": "s1", "name": "Семён Иванов", "entity_kind": "person"},
        {"mention_key": "s2", "name": "Семен", "entity_kind": "person"},
        {"mention_key": "s3", "name": "Семён", "entity_kind": "person"},
    ]
    el, ea, eas, et = _build_person_glossary_index(edge_tc, edge_entries, edge_mentions)
    eanc, _ = _deterministic_v2_person_merges(edge_mentions, glossary_links=el, ambiguous_glossary_keys=ea, ambiguous_stripped=eas, person_token_concepts=et)
    assert eanc["hp1"] == eanc["hp2"] == eanc["hp3"] and "hm" not in eanc and "mhp" not in eanc
    assert eanc["ad1"] == eanc["ad2"] and "ab1" not in eanc and "du1" not in eanc
    assert eanc["s1"] == eanc["s2"] == eanc["s3"]

    # Multiple matching full names in mentions (Harry Potter + Harry Smith) keep bare "Harry" ambiguous.
    multi_harry_mentions = [
        {"mention_key": "a", "name": "Harry Potter", "entity_kind": "person"},
        {"mention_key": "b", "name": "Harry Smith", "entity_kind": "person"},
        {"mention_key": "c", "name": "Harry", "entity_kind": "person"},
    ]
    mh_links, mh_amb, _, _ = _build_person_glossary_index(term_concepts[:1], (), multi_harry_mentions)
    assert "harry" in mh_amb and "harry" not in mh_links


def test_mr2_generic_cross_chapter_exclusion_cluster_signals_and_non_person_preservation() -> None:
    """MR 2: exclude cross-chapter generic person exact/token pairs, evaluate traits at cluster level, keep non-person links."""
    # 1. Cross-chapter generic descriptors (boy/Boy/man/woman/girl/giant/old man) must NOT form cross-chapter pairs.
    generic_mentions = [
        {"mention_key": "g-boy-0", "name": "the boy", "entity_kind": "person", "position_key": format_position_key(0, 5, 0)},
        {"mention_key": "g-boy-1", "name": "the boy", "entity_kind": "person", "position_key": format_position_key(1, 5, 0)},
        {"mention_key": "g-cap-0", "name": "Boy", "entity_kind": "person", "position_key": format_position_key(0, 6, 0)},
        {"mention_key": "g-cap-1", "name": "Boy", "entity_kind": "person", "position_key": format_position_key(2, 6, 0)},
        {"mention_key": "g-man-0", "name": "old man", "entity_kind": "person", "position_key": format_position_key(0, 7, 0)},
        {"mention_key": "g-man-1", "name": "old man", "entity_kind": "person", "position_key": format_position_key(3, 7, 0)},
        {"mention_key": "g-gia-0", "name": "a giant", "entity_kind": "person", "position_key": format_position_key(0, 8, 0)},
        {"mention_key": "g-gia-1", "name": "the giant", "entity_kind": "person", "position_key": format_position_key(4, 8, 0)},
        {"mention_key": "g-wom-0", "name": "woman", "entity_kind": "person", "position_key": format_position_key(0, 9, 0)},
        {"mention_key": "g-wom-1", "name": "woman", "entity_kind": "person", "position_key": format_position_key(5, 9, 0)},
        {"mention_key": "g-gir-0", "name": "girl", "entity_kind": "person", "position_key": format_position_key(0, 10, 0)},
        {"mention_key": "g-gir-1", "name": "girl", "entity_kind": "person", "position_key": format_position_key(6, 10, 0)},
    ]
    gen_pairs = build_alias_candidate_pairs(generic_mentions, cluster_aware_context=True, context_block_window=30, context_neighbors_low_signal=4)
    assert gen_pairs == ()

    # 2. Cluster-level check: anchor has 0 facts/no form/no hint, while a pre-merged member has form or fact ->
    #    entire preliminary cluster is high-signal and still reaches a named character > 30 blocks away in the same chapter!
    for signal_kind in ("fact", "form", "hint"):
        cluster_mentions: list[dict[str, Any]] = [
            {"mention_key": "g-anc", "name": "the giant", "entity_kind": "person", "position_key": format_position_key(0, 5, 0)},
            {
                "mention_key": "g-mem", "name": "the giant", "entity_kind": "person",
                "position_key": format_position_key(0, 6, 0),
                **({"form": {"form_key": "fk-1", "family": "human"}} if signal_kind == "form" else {}),
                **({"alias_of_hint": "unmatched epithet"} if signal_kind == "hint" else {}),
            },
            {"mention_key": "named-far", "name": "Hagrid", "entity_kind": "person", "position_key": format_position_key(0, 60, 0)},
        ]
        fc = {"g-mem": 1} if signal_kind == "fact" else {}
        pairs_with_cluster = build_alias_candidate_pairs(
            cluster_mentions,
            fact_counts=fc,
            pre_merged_anchors={"g-anc": "g-anc", "g-mem": "g-anc"},
            cluster_aware_context=True,
            context_block_window=30,
            context_neighbors_low_signal=4,
        )
        assert ("g-anc", "named-far") in pairs_with_cluster, f"cluster-level {signal_kind} must keep far same-chapter link"

    # Low-signal generic mention (0 facts/form/hint across cluster) does NOT reach 55 blocks away,
    # while a nearby (<= 30 blocks) named neighbor IS still paired.
    low_sig_mentions = [
        {"mention_key": "g-low", "name": "the boy", "entity_kind": "person", "position_key": format_position_key(0, 5, 0)},
        {"mention_key": "named-near", "name": "Harry", "entity_kind": "person", "position_key": format_position_key(0, 10, 0)},
        {"mention_key": "named-far", "name": "Snape", "entity_kind": "person", "position_key": format_position_key(0, 80, 0)},
    ]
    low_pairs = build_alias_candidate_pairs(
        low_sig_mentions, cluster_aware_context=True, context_block_window=30, context_neighbors_low_signal=4,
    )
    assert ("g-low", "named-near") in low_pairs
    assert ("g-low", "named-far") not in low_pairs

    # 3. Blocker #2: capitalized generic descriptors ("The Giant", "Великан", "Old Man") still get same-chapter
    #    contextual blocking while producing zero cross-chapter pairs with another chapter's generic descriptor.
    cap_generic_mentions = [
        {
            "mention_key": "cap-g0", "name": "The Giant", "entity_kind": "person",
            "position_key": format_position_key(0, 5, 0), "form": {"form_key": "fk-1", "family": "human"},
        },
        {"mention_key": "cap-h0", "name": "Rubeus Hagrid", "entity_kind": "person", "position_key": format_position_key(0, 60, 0)},
        {
            "mention_key": "cap-g4", "name": "The Giant", "entity_kind": "person",
            "position_key": format_position_key(4, 5, 0), "form": {"form_key": "fk-1", "family": "human"},
        },
        {"mention_key": "cap-ru0", "name": "Великан", "entity_kind": "person", "position_key": format_position_key(1, 10, 0)},
        {"mention_key": "cap-ru-h", "name": "Рубеус Хагрид", "entity_kind": "person", "position_key": format_position_key(1, 12, 0)},
        {"mention_key": "cap-ru4", "name": "Великан", "entity_kind": "person", "position_key": format_position_key(5, 10, 0)},
    ]
    cap_pairs = build_alias_candidate_pairs(
        cap_generic_mentions, cluster_aware_context=True, context_block_window=30, context_neighbors_low_signal=4,
    )
    assert ("cap-g0", "cap-h0") in cap_pairs and ("cap-g0", "cap-g4") not in cap_pairs
    assert ("cap-ru-h", "cap-ru0") in cap_pairs and ("cap-ru0", "cap-ru4") not in cap_pairs

    # 4. Important #5: weak `:tok:` hint match ("Harry's cousin" -> Harry Potter) MUST NOT suppress contextual
    #    blocking with adjacent "Dudley Dursley", whereas a strong exact/stripped/gloss hint still suppresses noise.
    weak_hint_mentions = [
        {
            "mention_key": "wh-boy", "name": "the boy", "entity_kind": "person",
            "alias_of_hint": "Harry's cousin", "position_key": format_position_key(0, 10, 0),
        },
        {"mention_key": "wh-dud", "name": "Dudley Dursley", "entity_kind": "person", "position_key": format_position_key(0, 11, 0)},
        {"mention_key": "wh-hp", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(0, 50, 0)},
    ]
    wh_pairs = build_alias_candidate_pairs(
        weak_hint_mentions, cluster_aware_context=True, context_block_window=30, context_neighbors_low_signal=4,
    )
    assert ("wh-boy", "wh-dud") in wh_pairs and ("wh-boy", "wh-hp") in wh_pairs

    strong_hint_mentions = [
        {
            "mention_key": "sh-boy", "name": "the boy", "entity_kind": "person",
            "alias_of_hint": "Harry Potter", "position_key": format_position_key(0, 10, 0),
        },
        {"mention_key": "sh-dud", "name": "Dudley Dursley", "entity_kind": "person", "position_key": format_position_key(0, 11, 0)},
        {"mention_key": "sh-hp", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(0, 50, 0)},
    ]
    sh_pairs = build_alias_candidate_pairs(
        strong_hint_mentions, cluster_aware_context=True, context_block_window=30, context_neighbors_low_signal=4,
    )
    assert ("sh-boy", "sh-hp") in sh_pairs and ("sh-boy", "sh-dud") not in sh_pairs

    # 5. Non-person entity types (animal, creature, object, location) preserve cross-chapter links completely.
    non_person_mentions = [
        {"mention_key": "a1", "name": "snowy owl", "entity_kind": "animal", "position_key": format_position_key(0, 1, 0)},
        {"mention_key": "a2", "name": "snowy owl", "entity_kind": "animal", "position_key": format_position_key(5, 1, 0)},
        {"mention_key": "c1", "name": "three-headed dog", "entity_kind": "creature", "position_key": format_position_key(1, 1, 0)},
        {"mention_key": "c2", "name": "three-headed dog", "entity_kind": "creature", "position_key": format_position_key(6, 1, 0)},
        {"mention_key": "o1", "name": "Sorting Hat", "entity_kind": "object", "position_key": format_position_key(2, 1, 0)},
        {"mention_key": "o2", "name": "Sorting Hat", "entity_kind": "object", "position_key": format_position_key(7, 1, 0)},
        {"mention_key": "l1", "name": "Privet Drive", "entity_kind": "location", "position_key": format_position_key(0, 2, 0)},
        {"mention_key": "l2", "name": "Privet Drive", "entity_kind": "location", "position_key": format_position_key(8, 2, 0)},
    ]
    np_pairs = build_alias_candidate_pairs(non_person_mentions, cluster_aware_context=True, context_block_window=30, context_neighbors_low_signal=4)
    assert set(np_pairs) == {("a1", "a2"), ("c1", "c2"), ("o1", "o2"), ("l1", "l2")}


async def test_mr2_pinned_deterministic_links_prevent_mid_generation_term_drift_and_support_legacy_fallback(
    tmp_path: Path,
) -> None:
    """MR 2: deterministic pre-links are pinned on ALIAS scope across term edits/splits/hot retries; legacy scopes fall back safely."""
    from dataclasses import replace

    from linguary.adapters.db.illustration_models import IllustrationScopeRow
    from linguary.application.analysis_pass_cache import encode_pass
    from linguary.application.llm_dto import GlossaryCandidateResponse, NarrativeAnalysisResponse, QuotedSceneResponse
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    alias_calls = 0

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal alias_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if "Harry Potter" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-hp-{bid}", "Harry Potter", "person", None, TextEvidenceDTO(bid, text, "Harry Potter", 1), None))
                    elif "Harry" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-h-{bid}", "Harry", "person", None, TextEvidenceDTO(bid, text, "Harry", 1), None))
                    if "Mr Dursley" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-mr-{bid}", "Mr Dursley", "person", None, TextEvidenceDTO(bid, text, "Mr Dursley", 1), None))
                    if "Mrs Dursley" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-mrs-{bid}", "Mrs Dursley", "person", None, TextEvidenceDTO(bid, text, "Mrs Dursley", 1), None))
                    if "John" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-j-{bid}", "John", "person", None, TextEvidenceDTO(bid, text, "John", 1), None))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            alias_calls += 1
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "different", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Slender figure", "design_assumption", (), "Силуэт"),),
            )
        raise AssertionError(req.kind)

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-0", "Chapter 1", [("b0", "Harry Potter greeted Mr Dursley, Mrs Dursley, and John.")]),
            ("sec-1", "Chapter 2", [("b1", "Harry met Mr Dursley, Mrs Dursley, and John again.")]),
        ],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr2-pin",
    )
    with harness.uow.transaction() as tx:
        for cid, src, ru in (
            ("c-hp", "Harry Potter", "Гарри Поттер"),
            ("c-mr", "Mr Dursley", "Мистер Дурсль"),
            ("c-mrs", "Mrs Dursley", "Миссис Дурсль"),
        ):
            tx.glossary.save(TermConcept(
                id=cid, book_id=harness.book_id, type=ConceptType.PERSON, canonical_source_text=src,
                status=TermStatus.APPROVED, variants=(TermVariant(cid, "ru", ru, status=TermStatus.APPROVED),),
            ))

    ref, gen_id = _create_and_plan(harness)
    # Run ONLY EXTRACT tasks so ALIAS scopes get planned and persisted with pinned deterministic_same_edges.
    while True:
        with harness.uow.read_transaction() as tx:
            pending = [
                t for t in tx.tasks.list_for_book(harness.book_id)
                if t.status is TaskStatus.PENDING and t.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE
            ]
            alias_now = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.ALIAS)
        if alias_now or not pending:
            break
        await ref.run_task(pending[0])

    with harness.uow.transaction() as tx:
        alias_scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.ALIAS)
        assert len(alias_scopes) == 1
        pinned = alias_scopes[0].summary.get("deterministic_same_edges")
        assert isinstance(pinned, (list, tuple)) and len(pinned) == 3  # Harry+HP, Mr+Mr, Mrs+Mrs!

        # Mid-generation term_concepts drift: reclassify Harry Potter to TERM and add John as PERSON!
        tx.glossary.save(TermConcept(
            id="c-hp", book_id=harness.book_id, type=ConceptType.TERM, canonical_source_text="Harry Potter",
            status=TermStatus.APPROVED, variants=(TermVariant("c-hp", "ru", "Гарри Поттер", status=TermStatus.APPROVED),),
        ))
        tx.glossary.save(TermConcept(
            id="c-john", book_id=harness.book_id, type=ConceptType.PERSON, canonical_source_text="John",
            status=TermStatus.APPROVED, variants=(TermVariant("c-john", "ru", "Джон", status=TermStatus.APPROVED),),
        ))

    # Finish ALIAS -> pinned links keep Harry+HP merged and keep John#1 != John#2 and Mr != Mrs!
    await _drain_ref_tasks(harness, ref)
    assert alias_calls == 1
    with harness.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.ENTITY)
        payloads = [item.raw_payload() for item in entities]
        hp = [p for p in payloads if p["canonical_name"] == "Harry Potter"]
        assert len(hp) == 1 and hp[0]["mention_count"] == 2
        assert sum(1 for p in payloads if p["canonical_name"] == "John") == 2
        assert sum(1 for p in payloads if p["canonical_name"] == "Mr Dursley") == 1
        assert sum(1 for p in payloads if p["canonical_name"] == "Mrs Dursley") == 1

    # Part B: Verify split ALIAS scope (parent alias:p0000 in SPLIT state) still preserves pinned edges!
    with harness.uow.read_transaction() as tx:
        from linguary.application.illustration_reference import _extract_pinned_deterministic_edges
        sc_parent = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.ALIAS)[0]
        split_parent = replace(sc_parent, state=IllustrationScopeState.SPLIT)
        split_child = replace(
            sc_parent,
            scope_key=f"{sc_parent.scope_key}.d1.0",
            summary={k: v for k, v in sc_parent.summary.items() if k != "deterministic_same_edges"},
        )
        assert _extract_pinned_deterministic_edges([split_child, split_parent]) == [
            (str(a), str(b)) for a, b in sc_parent.summary["deterministic_same_edges"]
        ]

    # Legacy pre-MR2 ALIAS scope without "deterministic_same_edges" in summary falls back safely & preserves "different"!
    leg_dir = tmp_path / "leg"
    leg_dir.mkdir(parents=True, exist_ok=True)
    harness_leg = _seed_book_with_narrative(
        leg_dir,
        sections_blocks=[
            ("sec-0", "Chapter 1", [("b0", "Harry Potter met Mr Dursley, Mrs Dursley, and John.")]),
            ("sec-1", "Chapter 2", [("b1", "Harry Potter saw Mr Dursley, Mrs Dursley, and John.")]),
        ],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr2-legacy",
    )
    with harness_leg.uow.transaction() as tx:
        # Add narrative candidate for Mr Dursley and TermConcept for Harry Potter + Mr/Mrs Dursley
        p0 = next(p for p in tx.analyses.list_passes_for_book(harness_leg.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="") if p.section_id == "sec-0")
        enc0 = encode_pass(NarrativeAnalysisResponse(
            translation_instructions="Ровный стиль.", chapter_summary="Ch 1.",
            glossary_candidates=(GlossaryCandidateResponse("Harry Potter", ConceptType.PERSON, "Гарри Поттер", 0.95, False),),
            scenes=(QuotedSceneResponse("b0", "b0", "Сцена 1", "Дом", ("Harry Potter",)),),
        ))
        enc0["input_suggestions"] = list(p0.payload["input_suggestions"])
        enc0["input_context"] = dict(p0.payload["input_context"])
        tx.analyses.save_pass(replace(p0, payload=enc0, output_sha256=canonical_sha(enc0)))
        p1 = next(p for p in tx.analyses.list_passes_for_book(harness_leg.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="") if p.section_id == "sec-1")
        enc1 = {**dict(p1.payload), "input_context": {**dict(p1.payload["input_context"]), "parallel_batch": True}}
        tx.analyses.save_pass(replace(p1, payload=enc1, output_sha256=canonical_sha(enc1)))
        for cid, src, ru in (
            ("c-hp", "Harry Potter", "Гарри Поттер"),
            ("c-mr", "Mr Dursley", "Мистер Дурсль"),
            ("c-mrs", "Mrs Dursley", "Миссис Дурсль"),
        ):
            tx.glossary.save(TermConcept(
                id=cid, book_id=harness_leg.book_id, type=ConceptType.PERSON, canonical_source_text=src,
                status=TermStatus.APPROVED, variants=(TermVariant(cid, "ru", ru, status=TermStatus.APPROVED),),
            ))

    ref_leg, gen_leg = _create_and_plan(harness_leg)
    while True:
        with harness_leg.uow.read_transaction() as tx:
            pending = [
                t for t in tx.tasks.list_for_book(harness_leg.book_id)
                if t.status is TaskStatus.PENDING and t.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE
            ]
            alias_now = tx.illustrations.list_scopes(gen_leg, stage=IllustrationScopeStage.ALIAS)
        if alias_now or not pending:
            break
        await ref_leg.run_task(pending[0])

    # Strip "deterministic_same_edges" to simulate a pre-MR2 persisted ALIAS scope before completion!
    with harness_leg.uow.transaction() as tx:
        sc = tx.illustrations.list_scopes(gen_leg, stage=IllustrationScopeStage.ALIAS)[0]
        row = tx.illustrations._session.get(IllustrationScopeRow, sc.id)
        assert row is not None
        row.summary_json = {k: v for k, v in row.summary_json.items() if k != "deterministic_same_edges"}
        tx.illustrations._session.flush()

    await _drain_ref_tasks(harness_leg, ref_leg)
    with harness_leg.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_leg, kind=IllustrationRegistryKind.ENTITY)
        payloads = [item.raw_payload() for item in entities]
        by_name = {p["canonical_name"]: p for p in payloads if p["canonical_name"] != "John"}
        assert by_name["Harry Potter"]["mention_count"] == 2
        assert by_name["Mr Dursley"]["mention_count"] == 2
        assert by_name["Mrs Dursley"]["mention_count"] == 2
        assert by_name["Mr Dursley"]["entity_id"] != by_name["Mrs Dursley"]["entity_id"]
        assert sum(1 for p in payloads if p["canonical_name"] == "John") == 2

    # Blocker #3: 5-mention "unknown"-verdict legacy pre-MR2 ALIAS bucket with TermConcept("Vernon Dursley")
    # + TermConcept("Mr. Dursley") + shifted form tie-breaker must NOT leak unpersisted intra-bucket edges
    # and must NOT perform MR2 cross-concept consolidation!
    leg5_dir = tmp_path / "leg5"
    leg5_dir.mkdir(parents=True, exist_ok=True)

    def _handler_leg5(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions_out: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if "Vernon Dursley" in text:
                        form = IllustrationFormEvidenceDTO("human", "man", "adult", TextEvidenceDTO(bid, text, "Vernon Dursley", 1)) if bid == "b3" else None
                        mentions_out.append(IllustrationMentionV2DTO(f"m-v-{bid}", "Vernon Dursley", "person", None, TextEvidenceDTO(bid, text, "Vernon Dursley", 1), form))
                    if "Mr. Dursley" in text:
                        mentions_out.append(IllustrationMentionV2DTO(f"m-mr-{bid}", "Mr. Dursley", "person", None, TextEvidenceDTO(bid, text, "Mr. Dursley", 1), None))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions_out), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "unknown", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Stout figure", "design_assumption", (), "Силуэт"),),
            )
        raise AssertionError(req.kind)

    harness_leg5 = _seed_book_with_narrative(
        leg5_dir,
        sections_blocks=[
            ("sec-0", "Chapter 1", [
                ("b0", "Vernon Dursley met Mr. Dursley."),
                ("b1", "Vernon Dursley walked past Mr. Dursley."),
                ("b2", "Vernon Dursley frowned."),
                ("b3", "Vernon Dursley shouted."),
                ("b4", "Vernon Dursley left."),
            ]),
        ],
        handler=_handler_leg5,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr2-legacy-k5",
    )
    # Pre-MR2 planning had only TermConcept("Mr. Dursley") -> 5 Vernon mentions get 7 star+chain ALIAS pairs!
    with harness_leg5.uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-mr", book_id=harness_leg5.book_id, type=ConceptType.PERSON, canonical_source_text="Mr. Dursley",
            status=TermStatus.APPROVED, variants=(TermVariant("c-mr", "ru", "Мистер Дурсль", status=TermStatus.APPROVED),),
        ))

    ref_leg5, gen_leg5 = _create_and_plan(harness_leg5)
    while True:
        with harness_leg5.uow.read_transaction() as tx:
            pending = [
                t for t in tx.tasks.list_for_book(harness_leg5.book_id)
                if t.status is TaskStatus.PENDING and t.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE
            ]
            alias_now = tx.illustrations.list_scopes(gen_leg5, stage=IllustrationScopeStage.ALIAS)
        if alias_now or not pending:
            break
        await ref_leg5.run_task(pending[0])

    # Strip "deterministic_same_edges" (simulating pre-MR2 persisted ALIAS scope) AND add TermConcept("Vernon Dursley")!
    with harness_leg5.uow.transaction() as tx:
        sc = tx.illustrations.list_scopes(gen_leg5, stage=IllustrationScopeStage.ALIAS)[0]
        row = tx.illustrations._session.get(IllustrationScopeRow, sc.id)
        assert row is not None
        row.summary_json = {k: v for k, v in row.summary_json.items() if k != "deterministic_same_edges"}
        tx.illustrations._session.flush()
        tx.glossary.save(TermConcept(
            id="c-vernon", book_id=harness_leg5.book_id, type=ConceptType.PERSON, canonical_source_text="Vernon Dursley",
            status=TermStatus.APPROVED, variants=(TermVariant("c-vernon", "ru", "Вернон Дурсль", status=TermStatus.APPROVED),),
        ))

    await _drain_ref_tasks(harness_leg5, ref_leg5)
    with harness_leg5.uow.read_transaction() as tx:
        entities, _ = tx.illustrations.query_registry_items(gen_leg5, kind=IllustrationRegistryKind.ENTITY)
        payloads = [item.raw_payload() for item in entities]
        vernons = [p for p in payloads if p["canonical_name"] == "Vernon Dursley"]
        mrs = [p for p in payloads if p["canonical_name"] == "Mr. Dursley"]
        assert len(vernons) == 5 and all(p["mention_count"] == 1 for p in vernons), payloads
        assert len(mrs) == 1 and mrs[0]["mention_count"] == 2, payloads


def test_mr2_before_after_measurement_on_fixed_multi_chapter_fixture_with_real_sizer() -> None:
    """Verify MR 2 ALIAS reductions under I2's larger request and page defaults.

    Require at least 70% fewer pairs and 60% fewer wire-sized scopes, with zero false merges.
    """
    from collections import Counter, defaultdict
    from collections.abc import Mapping, Sequence

    from linguary.application.illustration_reference import (
        _V2_CONTEXT_BLOCK_WINDOW,
        _V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
        _build_person_glossary_index,
        _deterministic_v2_person_merges,
        _merge_zero_fact_orphan_clusters,
    )
    from linguary.application.illustration_source import SectionManifestEntry
    from linguary.application.llm_dto import GlossaryCandidateResponse, NarrativeAnalysisResponse
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    policy = IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY)
    assert policy.max_request_bytes == 40_960
    assert policy.repair_reserve_bytes == 1_200
    assert policy.identity_candidate_page_size == 64
    sizer = _real_sizer()

    mentions: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    truth: dict[str, str] = {}
    seq = 0

    def _add(sec: int, blk: int, name: str, gt: str, *, hint: str | None = None, fact: str | None = None, has_form: bool = False) -> None:
        nonlocal seq
        seq += 1
        mk = f"extract:p{sec:04d}::m-{seq:04d}"
        m: dict[str, Any] = {
            "mention_key": mk, "name": name, "entity_kind": "person", "alias_of_hint": hint,
            "quote": f"{name} stood near the doorway in chapter {sec + 1}, block {blk}.",
            "position_key": format_position_key(sec, blk, 0),
        }
        if has_form:
            m["form"] = {"form_key": "fk-human", "family": "human"}
        mentions.append(m)
        truth[mk] = gt
        if fact:
            facts.append({"fact_id": f"f-{seq:04d}", "subject_mention_key": mk, "temporal_scope": "permanent", "description_ru": fact, "position_key": m["position_key"]})

    for sec in range(10):
        _add(sec, 2, "Harry Potter", "harry", fact="Шрам молнией" if sec == 0 else None, has_form=(sec == 0))
        for k in range(4):
            _add(sec, 10 + k * 25, "Harry", "harry", hint="Harry Potter" if (sec == 1 and k == 0) else None)
        _add(sec, 12, "the boy", "harry")
        _add(sec, 45, "the man", f"bg_man_{sec}")
        _add(sec, 70, "a woman", f"bg_woman_{sec}")
        _add(sec, 95, "old man", f"bg_old_{sec}")
        if sec <= 2:
            _add(sec, 4, "Mr. Dursley", "vernon", has_form=(sec == 0))
            _add(sec, 6, "Mrs. Dursley", "petunia", has_form=(sec == 0))
            _add(sec, 15, "Vernon Dursley", "vernon")
            _add(sec, 16, "Uncle Vernon", "vernon")
            _add(sec, 17, "Petunia Dursley", "petunia")
            _add(sec, 18, "Aunt Petunia", "petunia")
            _add(sec, 20, "Dudley Dursley", "dudley")
            _add(sec, 22, "Dudley", "dudley")
            _add(sec, 24, "Dursley", "vernon" if sec % 2 == 0 else "dudley")
        if sec in {0, 3, 5, 8}:
            _add(sec, 28, "the giant", "hagrid", fact="Густая чёрная борода" if sec == 3 else None, has_form=(sec == 3))
            _add(sec, 63 if sec == 3 else 30, "Rubeus Hagrid", "hagrid", has_form=(sec == 0))
            _add(sec, 68 if sec == 3 else 35, "Hagrid", "hagrid")
            _add(sec, 5, "Albus Dumbledore", "dumbledore", has_form=(sec == 0))
            _add(sec, 19, "Professor Dumbledore", "dumbledore")
            _add(sec, 39, "Dumbledore", "dumbledore")
            _add(sec, 7, "Minerva McGonagall", "mcgonagall", has_form=(sec == 0))
            _add(sec, 21, "Professor McGonagall", "mcgonagall")
            _add(sec, 55, "McGonagall", "mcgonagall")
        if sec >= 4:
            _add(sec, 11, "Ron Weasley", "ron", has_form=(sec == 4))
            _add(sec, 34, "Ron", "ron")
            _add(sec, 51, "Fred Weasley", "fred")
            _add(sec, 52, "Weasley", "ron" if sec % 2 == 0 else "fred")
            _add(sec, 13, "Hermione Granger", "hermione", has_form=(sec == 4))
            _add(sec, 38, "Hermione", "hermione")
            _add(sec, 42, "Professor Snape", "snape", has_form=(sec == 4))
            _add(sec, 66, "Snape", "snape")
            _add(sec, 110, "John", f"john_{sec}")

    term_concepts = [
        TermConcept(id="c-hp", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Harry Potter", status=TermStatus.APPROVED, variants=(TermVariant("c-hp", "ru", "Гарри Поттер", status=TermStatus.APPROVED),)),
        TermConcept(id="c-mr", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mr. Dursley", status=TermStatus.APPROVED, variants=(TermVariant("c-mr", "ru", "Мистер Дурсль", status=TermStatus.APPROVED),)),
        TermConcept(id="c-mrs", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mrs. Dursley", status=TermStatus.APPROVED, variants=(TermVariant("c-mrs", "ru", "Миссис Дурсль", status=TermStatus.APPROVED),)),
    ]
    cand_names = (
        "Harry Potter", "Harry", "Vernon Dursley", "Uncle Vernon", "Mr. Dursley",
        "Petunia Dursley", "Aunt Petunia", "Mrs. Dursley", "Dudley Dursley", "Dudley",
        "Rubeus Hagrid", "Hagrid", "Albus Dumbledore", "Professor Dumbledore", "Dumbledore",
        "Minerva McGonagall", "Professor McGonagall", "McGonagall",
        "Ron Weasley", "Ron", "Fred Weasley", "Hermione Granger", "Hermione",
        "Professor Snape", "Snape",
    )
    entries = (
        SectionManifestEntry(
            section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
            narrative=NarrativeAnalysisResponse("Style", "Summary", glossary_candidates=tuple(
                GlossaryCandidateResponse(n, ConceptType.PERSON, n, 0.95, False) for n in cand_names
            )),
        ),
    )
    fact_counts = Counter(str(f["subject_mention_key"]) for f in facts)
    mention_by_key = {m["mention_key"]: m for m in mentions}

    def _scope_count(pairs: Sequence[tuple[str, str]], pre_merged: Mapping[str, str]) -> int:
        f_by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in facts:
            f_by_a[pre_merged.get(f["subject_mention_key"], f["subject_mention_key"])].append(
                {"fact_id": f["fact_id"], "temporal_scope": f["temporal_scope"], "description_ru": f["description_ru"]}
            )
        entries_p = [
            {
                "pair_id": f"pair-{canonical_sha({'a': a, 'b': b})[:12]}", "entity_kind": "person",
                "left": {"mention_key": a, "name": mention_by_key[a]["name"], "quote": mention_by_key[a]["quote"], "facts": f_by_a[a][:4]},
                "right": {"mention_key": b, "name": mention_by_key[b]["name"], "quote": mention_by_key[b]["quote"], "facts": f_by_a[b][:4]},
            }
            for a, b in pairs
        ]
        pages = pack_items_by_wire_budget(
            entries_p,
            build_request=lambda batch: IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_ALIAS, stage=IllustrationScopeStage.ALIAS,
                input_payload={"pairs": list(batch)}, book_id="b1", conditions_id=None, policy=policy,
            ),
            sizer=sizer, target_bytes=policy.initial_target_bytes, max_items=policy.identity_candidate_page_size,
        )
        return len(pages)

    # Pre-MR2 baseline
    base_links = {"harry potter": "c-hp", "harry": "c-hp", "potter": "c-hp", "mr dursley": "c-mr", "mrs dursley": "c-mrs"}
    base_tok = {"harry": {"c-hp"}, "potter": {"c-hp"}, "dursley": {"c-mr", "c-mrs"}}
    pm_base, _det_base = _deterministic_v2_person_merges(
        mentions, glossary_links=base_links, ambiguous_glossary_keys={"dursley"},
        person_token_concepts=base_tok, fact_counts=fact_counts, group_by_concept=False,
    )
    pairs_base = build_alias_candidate_pairs(
        mentions, glossary_links=base_links, fact_counts=fact_counts, pre_merged_anchors=pm_base,
        exclude_generic_cross_chapter=False, cluster_aware_context=False,
    )
    scopes_base = _scope_count(pairs_base, pm_base)

    # MR 2
    p_links, p_amb, p_amb_s, p_tok = _build_person_glossary_index(term_concepts, entries, mentions)
    pm_new, det_new = _deterministic_v2_person_merges(
        mentions, glossary_links=p_links, ambiguous_glossary_keys=p_amb,
        ambiguous_stripped=p_amb_s, person_token_concepts=p_tok, fact_counts=fact_counts, group_by_concept=True,
    )
    pairs_new = build_alias_candidate_pairs(
        mentions, glossary_links=p_links, fact_counts=fact_counts, pre_merged_anchors=pm_new,
        exclude_generic_cross_chapter=True, cluster_aware_context=True,
        context_block_window=_V2_CONTEXT_BLOCK_WINDOW, context_neighbors_low_signal=_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
    )
    scopes_new = _scope_count(pairs_new, pm_new)

    assert len(pairs_new) <= len(pairs_base) * 0.30
    assert scopes_new < scopes_base and scopes_new <= scopes_base * 0.40
    assert all(truth[a] == truth[b] for a, b in det_new)

    # Oracle ALIAS verdicts: 0 false merges and every main character resolved into 1 cluster.
    same = list(det_new) + [(a, b) for a, b in pairs_new if truth[a] == truth[b]]
    diff = [(a, b) for a, b in pairs_new if truth[a] != truth[b]]
    clusters = _merge_zero_fact_orphan_clusters(
        resolve_verdict_graph_clusters([m["mention_key"] for m in mentions], same_edges=same, diff_edges=diff),
        mention_by_key, fact_counts, diff,
    )
    assert all(len({truth[k] for k in c}) == 1 for c in clusters)
    for main_gt in ("harry", "vernon", "petunia", "dudley", "hagrid", "dumbledore", "mcgonagall", "ron", "hermione", "snape"):
        assert sum(1 for c in clusters if main_gt in {truth[k] for k in c}) == 1


def test_mr3_validate_card_forbids_design_assumption_basic_clothing_and_allows_source_fact(
    tmp_path: Path,
) -> None:
    """MR 3: new cards reject design_assumption in upper/lower/footwear while allowing confirmed source_fact clothing."""
    from dataclasses import replace
    from datetime import UTC, datetime

    from linguary.domain.illustrations import IllustrationScope

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Chapter 1", [("b0", "A quiet hall.")])],
        handler=lambda _req: None,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
    )
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)
    now = datetime.now(UTC)
    scope = IllustrationScope(
        id="scope-mr3-card", generation_id="gen-1", parent_scope_id=None,
        stage=IllustrationScopeStage.DESIGN, scope_key="card:ent-1:fk-child",
        section_id=None, section_order=None, section_title=None, task_id=None,
        input_sha256="sha-in", state=IllustrationScopeState.RUNNING, reason_code=None,
        attempt_id=None, output_sha256=None, payload=None, created_at=now, updated_at=now,
        summary={
            "entity_id": "ent-1",
            "entity_names": ["Leo"],
            "style": "ink_watercolor",
            "card_rules_version": 3,
            "design_cutoff_position_key": "000001:000010:00000050",
            "fact_aliases": {"f1": "extract:p0000::f-uniform", "f2": "extract:p0000::f-boots"},
            "request_input": {
                "form_key": "fk-child", "family": "human", "form_class_en": "boy",
                "age_band": "child", "style": "ink_watercolor",
                "facts": [
                    {"fact_id": "f1", "slots": ["upper", "lower"], "operation": "set", "description_en": "Dark green uniform cloak"},
                    {"fact_id": "f2", "slots": ["footwear"], "operation": "set", "description_en": "Sturdy brown leather boots"},
                ],
            },
        },
    )
    # 1. Confirmed source_fact clothing on upper+lower and footwear is accepted alongside non-clothing assumption.
    ok_confirmed = ref._validate_card(
        scope,
        IllustrationDesignV2Response(
            "fk-child",
            (
                IllustrationVisualPartDTO(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт мальчика"),
                IllustrationVisualPartDTO(("upper", "lower"), "Dark green uniform cloak", "source_fact", ("f1",), None),
                IllustrationVisualPartDTO(("footwear",), "Sturdy brown leather boots", "source_fact", ("f2",), None),
            ),
        ),
    )
    assert ok_confirmed.ok and ok_confirmed.payload is not None

    # 2. Without clothing facts, empty clothing slots are valid, while design_assumption in upper/lower/footwear is rejected.
    no_cloth_scope = replace(
        scope,
        summary={
            **scope.summary,
            "fact_aliases": {},
            "request_input": {**scope.summary["request_input"], "facts": []},
        },
    )
    ok_empty_clothing = ref._validate_card(
        no_cloth_scope,
        IllustrationDesignV2Response(
            "fk-child",
            (
                IllustrationVisualPartDTO(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт мальчика"),
                IllustrationVisualPartDTO(("headwear",), "Simple wool cap", "design_assumption", (), "Шапка"),
            ),
        ),
    )
    assert ok_empty_clothing.ok

    for bad_slots, bad_desc in (
        (("upper",), "Plain dark shirt"),
        (("lower",), "Plain grey trousers"),
        (("upper", "lower"), "Plain dark wool robe"),
        (("footwear",), "Worn leather boots"),
    ):
        res = ref._validate_card(
            no_cloth_scope,
            IllustrationDesignV2Response(
                "fk-child",
                (
                    IllustrationVisualPartDTO(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт"),
                    IllustrationVisualPartDTO(bad_slots, bad_desc, "design_assumption", (), "Одежда по умолчанию"),
                ),
            ),
        )
        assert not res.ok
        assert "upper, lower, footwear" in res.repair_reason

    # 3. Persisted legacy card dict containing design_assumption in upper/lower is also rejected by _validate_card.
    legacy_card_dict = {
        "schema_version": 2,
        "entity_id": "ent-1",
        "form_key": "fk-child",
        "family": "human",
        "age_band": "child",
        "form_class_en": "boy",
        "design_cutoff_position_key": "000001:000010:00000050",
        "parts": [
            {"slots": ["silhouette"], "description_en": "Slender boy frame", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт"},
            {"slots": ["upper", "lower"], "description_en": "Plain dark wool robe", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Мантия"},
        ],
        "visual_anchor_en": "Slender boy frame, Plain dark wool robe.",
    }
    assert not ref._validate_card(no_cloth_scope, legacy_card_dict).ok


async def test_mr3_extract_and_design_rules_version_fingerprints_and_reuse(tmp_path: Path) -> None:
    """MR 3: v2 EXTRACT stamps extract_rules_version=2, DESIGN stamps card_rules_version=3, warm reuses both, stale pre-MR3 cache is skipped."""
    from collections import defaultdict
    from uuid import uuid4

    from linguary.application.illustration_reference import (
        _DESIGN_CARD_RULES_VERSION,
        _EXTRACT_RULES_VERSION,
    )
    from linguary.application.illustrations import revoke_active_in_transaction
    from linguary.domain.book_conditions import thaw
    from linguary.domain.illustrations import IllustrationScopeSpec

    text = "Leo pulled on a black school robe. Leo stepped into the corridor."
    calls: dict[LLMResponseKind, int] = defaultdict(int)

    def _ev(excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO("b-0", text, excerpt, occ)

    def _handler(req: LLMRequest[Any], _attempt: int) -> Any:
        calls[req.kind] += 1
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        "m1", "Leo", "person", None, _ev("Leo", 1),
                        IllustrationFormEvidenceDTO("human", "boy", "child", _ev("Leo", 1)),
                    ),
                    IllustrationMentionV2DTO("m2", "Leo", "person", None, _ev("Leo", 2), None),
                ),
                facts=(
                    IllustrationFactV2DTO(
                        "f1", "m1", "state_change", "Чёрная школьная мантия", "Black school robe",
                        ("upper", "lower"), "set", _ev("black school robe"),
                    ),
                ),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        # First attempt returns forbidden upper+lower design_assumption -> rejected; repair returns silhouette only!
        if not req.repair_turns:
            return IllustrationDesignV2Response(
                data["form_key"],
                (
                    IllustrationVisualPartDTO(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт"),
                    IllustrationVisualPartDTO(("upper", "lower"), "Plain tunic", "design_assumption", (), "Одежда"),
                ),
            )
        return IllustrationDesignV2Response(
            data["form_key"],
            (IllustrationVisualPartDTO(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт"),),
        )

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Chapter 1", [("b-0", text)])],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr3-ref-reuse",
    )
    ref, gen1_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert calls[LLMResponseKind.ILLUSTRATION_EXTRACT] == 1
    assert calls[LLMResponseKind.ILLUSTRATION_DESIGN] == 2  # rejected invented clothing, accepted silhouette on repair!

    with harness.uow.read_transaction() as tx:
        ext1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.EXTRACT)[0]
        des1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.DESIGN)[0]
        assert ext1.summary.get("extract_rules_version") == _EXTRACT_RULES_VERSION
        assert des1.summary.get("card_rules_version") == _DESIGN_CARD_RULES_VERSION
        facts1, _ = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.FACT)
        assert len(facts1) == 1
        assert facts1[0].raw_payload().get("extract_rules_version") == _EXTRACT_RULES_VERSION
        cards1, _ = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.DESIGN)
        assert len(cards1) == 1
        assert all(not ({"upper", "lower", "footwear"} & set(p["slots"])) for p in cards1[0].raw_payload()["parts"])

    # Warm Gen 2 reuses BOTH EXTRACT and DESIGN with 0 new LLM calls!
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="force_new")
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key="req-mr3-warm",
            source_sha256=snap.source_sha256,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(
            harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256,
        )
        ref.plan_scopes(tx, gen2, snap)
    await _drain_ref_tasks(harness, ref)

    assert calls[LLMResponseKind.ILLUSTRATION_EXTRACT] == 1  # reused!
    assert calls[LLMResponseKind.ILLUSTRATION_DESIGN] == 2  # reused!
    with harness.uow.read_transaction() as tx:
        ext2 = tx.illustrations.list_scopes(gen2.id, stage=IllustrationScopeStage.EXTRACT)[0]
        des2 = tx.illustrations.list_scopes(gen2.id, stage=IllustrationScopeStage.DESIGN)[0]
        assert ext2.summary.get("reused_from_scope_id") == ext1.id
        assert des2.summary.get("reused_from_scope_id") == des1.id
        facts2, _ = tx.illustrations.query_registry_items(gen2.id, kind=IllustrationRegistryKind.FACT)
        assert facts2[0].raw_payload().get("extract_rules_version") == _EXTRACT_RULES_VERSION

    # Legacy pre-MR3 EXTRACT payload (without extract_rules_version) MUST NOT fabricate extract_rules_version in FACT items.
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="legacy_check")
        gen3, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key="req-mr3-legacy-payload",
            source_sha256=snap.source_sha256,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen3 = tx.illustrations.seal_manifest(
            harness.book_id, gen3.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256,
        )
        legacy_payload = thaw(ext1.payload)
        for fact in legacy_payload["facts"]:
            fact.pop("extract_rules_version", None)
        legacy_summary = {k: v for k, v in thaw(ext1.summary).items() if k != "extract_rules_version"}
        tx.illustrations.upsert_scopes(
            gen3.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.EXTRACT,
                    scope_key=ext1.scope_key,
                    input_sha256="1" * 64,
                    section_id=ext1.section_id,
                    summary=legacy_summary,
                    state=IllustrationScopeState.ACCEPTED,
                    payload=legacy_payload,
                    output_sha256=canonical_sha(legacy_payload),
                )
            ],
        )
        rev = tx.illustrations.get_settings(harness.book_id, gen3.settings_id)
        assert rev is not None
        ref._advance_reference_pipeline(tx, gen3, rev, snap, id_factory=lambda: str(uuid4()))
    await _drain_ref_tasks(harness, ref)
    with harness.uow.read_transaction() as tx:
        facts3, _ = tx.illustrations.query_registry_items(gen3.id, kind=IllustrationRegistryKind.FACT)
        assert len(facts3) == 1
        assert "extract_rules_version" not in facts3[0].raw_payload()


def test_mr9b_card_inputs_age_eras_and_confirmed_time_jump_detection(tmp_path: Path) -> None:
    """MR 9B: _card_inputs separates age eras, keeps deferred age reveal as 1 card, protects adults from
    LLM time-jump mentions, and _find_confirmed_time_jumps detects only opening-block forward jumps
    outside double/UK-single dialogue, lore/biographical sentences, and prolepsis with exact char offsets."""
    from linguary.application.illustration_reference import (
        _canonicalize_form_timeline,
        _card_inputs,
        _find_confirmed_time_jumps,
    )
    from linguary.domain.illustration_appearance import (
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        build_form_key,
    )

    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "boy", "child")
    fk_adult = build_form_key("human", "woman", "adult")

    # 1. Saved pre-MR9B forms sharing LEGACY_HUMAN_FORM_KEY across infant -> child -> age=None produce 2 distinct cards.
    legacy_entity = {
        "canonical_name": "Leo",
        "aliases": [],
        "forms": [
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000000:00000010"},
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "boy", "age_band": "child", "known_at_position_key": "000001:000000:00000010"},
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "boy", "age_band": None, "known_at_position_key": "000007:000000:00000010"},
        ],
    }
    legacy_facts = [
        {"fact_id": "f-inf", "temporal_scope": "permanent", "form_key": LEGACY_HUMAN_FORM_KEY, "position_key": "000000:000000:00000009", "slots": ["upper", "lower"], "operation": "set", "description_en": "Wrapped in blankets"},
        {"fact_id": "f-ch", "temporal_scope": "permanent", "form_key": LEGACY_HUMAN_FORM_KEY, "position_key": "000001:000000:00000010", "slots": ["accessory"], "operation": "set", "description_en": "Round taped glasses"},
    ]
    cards_leg = {req["form_key"]: (cutoff, req) for cutoff, req, _ in _card_inputs(legacy_entity, legacy_facts, "ink_watercolor")}
    assert set(cards_leg) == {fk_infant, fk_child}
    assert [f["description_en"] for f in cards_leg[fk_infant][1]["facts"]] == ["Wrapped in blankets"]
    assert [f["description_en"] for f in cards_leg[fk_child][1]["facts"]] == ["Round taped glasses"]

    # 2. infant -> time jump (TIME_JUMP_FORM_KEY) -> human(age_band=None) creates ONLY infant card (never guesses unknown age).
    jump_entity = {
        "canonical_name": "Leo",
        "aliases": [],
        "forms": [
            {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000000:00000010"},
            {"form_key": TIME_JUMP_FORM_KEY, "family": None, "form_class_en": "time jump", "age_band": None, "known_at_position_key": "000001:000000:00000000"},
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "person", "age_band": None, "known_at_position_key": "000001:000000:00000040"},
        ],
    }
    cards_jump = _card_inputs(jump_entity, [], "ink_watercolor")
    assert len(cards_jump) == 1 and cards_jump[0][1]["form_key"] == fk_infant

    # 3. Deferred age reveal (age_band=None in Ch.1 -> adult in Ch.2 -> age_band=None in Ch.3) creates ONLY 1 card
    #    and preserves Ch.1 permanent facts!
    deferred_entity = {
        "canonical_name": "Ivo",
        "aliases": [],
        "forms": [
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "person", "age_band": None, "known_at_position_key": "000000:000000:00000010"},
            {"form_key": fk_adult, "family": "human", "form_class_en": "man", "age_band": "adult", "known_at_position_key": "000001:000000:00000010"},
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "man", "age_band": None, "known_at_position_key": "000002:000000:00000010"},
        ],
    }
    deferred_facts = [
        {"fact_id": "f-ch1", "temporal_scope": "permanent", "form_key": LEGACY_HUMAN_FORM_KEY, "position_key": "000000:000000:00000010", "slots": ["face"], "operation": "set", "description_en": "Broad nose"},
    ]
    cards_def = _card_inputs(deferred_entity, deferred_facts, "ink_watercolor")
    assert len(cards_def) == 1
    assert cards_def[0][1]["form_key"] == LEGACY_HUMAN_FORM_KEY
    assert [f["description_en"] for f in cards_def[0][1]["facts"]] == ["Broad nose"]

    # 4. Adult character survives LLM-emitted time-jump mention without wiping active adult era or facts.
    adult_norm, adult_mkeys, _, adult_cards, _ = _canonicalize_form_timeline([
        ("m1", {"form_key": fk_adult, "family": "human", "form_class_en": "woman", "age_band": "adult", "known_at_position_key": "000000:000000:00000010"}),
        ("m2", {"form_key": TIME_JUMP_FORM_KEY, "family": None, "form_class_en": "time jump", "age_band": None, "known_at_position_key": "000001:000000:00000010"}),
        ("m3", {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "woman", "age_band": None, "known_at_position_key": "000002:000000:00000010"}),
    ])
    assert list(adult_cards) == [fk_adult]
    assert adult_mkeys["m2"] == fk_adult and adult_mkeys["m3"] == fk_adult
    assert all(f["form_key"] != TIME_JUMP_FORM_KEY for f in adult_norm)

    # 5. Mid-block time jump preserves exact j_char offset so pre-jump mention at char 0 stays before barrier!
    mid_block_forms, _, _, _, _ = _canonicalize_form_timeline(
        [
            ("m0", {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000000:00000010"}),
            ("m1", {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "baby", "age_band": None, "known_at_position_key": "000001:000000:00000005"}),
            ("m2", {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "person", "age_band": None, "known_at_position_key": "000001:000000:00000045"}),
        ],
        time_jumps=((1, 0, 25, 10),),
    )
    assert [(f["form_key"], f["known_at_position_key"]) for f in mid_block_forms] == [
        (fk_infant, "000000:000000:00000010"),
        (fk_infant, "000001:000000:00000005"),
        (TIME_JUMP_FORM_KEY, "000001:000000:00000025"),
        (LEGACY_HUMAN_FORM_KEY, "000001:000000:00000045"),
    ]

    # 6. _find_confirmed_time_jumps detects only chapter/scene opening forward jumps and excludes UK single quotes,
    #    double quotes, mid-chapter backstory, biographical years, lore clauses, prolepsis (would/might/could), and short spans.
    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[
            ("sec-0", "Ch 1", [
                ("b0", "Ten years ago, the valley burned. He had lived there for ten years. She was ten years old. He was born in 1881; twenty years later he arrived in London."),
                ("b1", "‘Many years had passed since the castle was built,’ said the guide. 'Ten years later,' he whispered. \"Ten years later he vanished,\" said Mara. Years later, she might still remember that night."),
                ("b2", "Years had passed since anyone opened the dusty gallery. Many years had passed since the founders built the castle. Ten years passed in the old chronicle."),
            ]),
            ("sec-1", "Ch 2", [
                ("b3", "Nearly ten years had passed since the family's nephew had arrived on the step."),
                ("b4", "Five years later, Leo stood at the dark oak doorway."),
                ("b5", "Ten years later, the story in the dusty book ended."),
            ]),
        ],
        handler=lambda _r, _n: None,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr9b-jumps",
    )
    with harness.uow.read_transaction() as tx:
        doc = tx.documents.get(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        jumps = _find_confirmed_time_jumps(doc, snap)
    assert [(sec, blk, yrs) for sec, blk, _ch, yrs in jumps] == [(1, 0, 10), (1, 1, 5)]


async def test_mr9b_extract_fingerprint_invalidates_pre_mr9b_cache_and_reuses_warm_run(tmp_path: Path) -> None:
    """MR 9B: v2 EXTRACT fingerprint includes instructions content + form_key rules version; pre-MR9B cache misses cold,
    instruction/version change changes SHA, and warm consecutive MR-9B run reuses EXTRACT and DESIGN with 0 LLM calls."""
    from collections import defaultdict
    from unittest.mock import patch

    from linguary.application.illustration_reference import (
        _EXTRACT_RULES_VERSION,
        _build_extract_scope_spec,
    )
    from linguary.application.illustrations import revoke_active_in_transaction
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.illustration_appearance import FORM_KEY_RULES_VERSION, build_form_key
    from linguary.domain.illustrations import IllustrationScopeSpec

    text = "Leo, a young boy, wore round taped glasses. Leo stepped into the hall."
    calls: dict[LLMResponseKind, int] = defaultdict(int)

    def _ev(excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO("b-0", text, excerpt, occ)

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        calls[req.kind] += 1
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        "m1", "Leo", "person", None, _ev("Leo", 1),
                        IllustrationFormEvidenceDTO("human", "boy", "child", _ev("a young boy")),
                    ),
                    IllustrationMentionV2DTO(
                        "m2", "Leo", "person", None, _ev("Leo", 2),
                        IllustrationFormEvidenceDTO("human", "boy", None, _ev("Leo", 2)),
                    ),
                ),
                facts=(
                    IllustrationFactV2DTO(
                        "f1", "m1", "permanent", "Круглые очки", "Round taped glasses",
                        ("accessory",), "set", _ev("round taped glasses"),
                    ),
                ),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        parts = [IllustrationVisualPartDTO(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт")]
        for f in data["facts"]:
            parts.append(IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None))
        return IllustrationDesignV2Response(data["form_key"], tuple(parts))

    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Chapter 1", [("b-0", text)])],
        handler=_handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
        book_id="book-mr9b-fp",
    )
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)

    # 1. Seed a non-empty pre-MR9B EXTRACT cache (v2 rules, without instructions_sha256 / form_key_rules_version).
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        rev = tx.illustrations.get_settings(harness.book_id, head.settings_id)
        assert rev is not None
        gen_old, _ = tx.illustrations.create_or_get_generation(
            harness.book_id, settings_id=head.settings_id, request_key="req-pre-mr9b",
            source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen_old = tx.illustrations.seal_manifest(harness.book_id, gen_old.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        units = [{"source_unit_id": "sec-0:scene:0", "section_id": "sec-0", "section_order": 0, "section_title": "Chapter 1",
                  "scene_id": snap.entries[0].scenes[0].id, "scene_summary": snap.entries[0].scenes[0].summary,
                  "location": snap.entries[0].scenes[0].location, "participants": list(snap.entries[0].scenes[0].participants),
                  "blocks": [{"block_id": "b-0", "block_order": 0, "text": text}]}]
        old_sha = canonical_sha({
            "stage": IllustrationScopeStage.EXTRACT.value,
            "contract_version": 2, "extract_rules_version": 2,
            "request_input": {"units": units},
            "model_reference": rev.settings.model_for_stage(IllustrationScopeStage.EXTRACT),
            "route_id": harness.runtime.route_id(),
            "policy": rev.settings.policy.to_payload(),
        })
        new_spec = _build_extract_scope_spec(
            scope_key="extract:p0000", units=units, depth=0, revision=rev,
            route_id=harness.runtime.route_id(), book_id=harness.book_id, conditions_id=snap.conditions_id,
        )
        assert new_spec.input_sha256 != old_sha
        assert new_spec.summary["extract_rules_version"] == _EXTRACT_RULES_VERSION == 5
        assert new_spec.summary["form_key_rules_version"] == FORM_KEY_RULES_VERSION
        assert new_spec.summary["instructions_sha256"] == canonical_sha(_V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT])
        # Mutating instruction text MUST change input_sha256!
        with patch.dict(_V2_STAGE_INSTRUCTIONS, {IllustrationScopeStage.EXTRACT: _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT] + " "}):
            mutated = _build_extract_scope_spec(
                scope_key="extract:p0000", units=units, depth=0, revision=rev,
                route_id=harness.runtime.route_id(), book_id=harness.book_id, conditions_id=snap.conditions_id,
            )
            assert mutated.input_sha256 != new_spec.input_sha256

        tx.illustrations.upsert_scopes(gen_old.id, [IllustrationScopeSpec(
            stage=IllustrationScopeStage.EXTRACT, scope_key="extract:p0000", input_sha256=old_sha,
            section_id="sec-0", summary={"extract_rules_version": 2, "request_input": {"units": units}},
            state=IllustrationScopeState.ACCEPTED, payload={"schema_version": 2, "mentions": [], "facts": [], "covered_source_unit_ids": ["sec-0:scene:0"]},
            output_sha256="a" * 64,
        )])
        revoke_active_in_transaction(tx, harness.book_id, reason_code="upgrade")

    # 2. Cold MR-9B Gen 1 misses pre-MR9B cache -> runs fresh EXTRACT & DESIGN with consistent child era keys!
    ref, gen1_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)
    assert calls[LLMResponseKind.ILLUSTRATION_EXTRACT] == 1
    assert calls[LLMResponseKind.ILLUSTRATION_DESIGN] == 1
    fk_child = build_form_key("human", "boy", "child")
    with harness.uow.read_transaction() as tx:
        ext1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.EXTRACT)[0]
        des1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.DESIGN)[0]
        assert "reused_from_scope_id" not in ext1.summary
        ent1 = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.ENTITY)[0][0].raw_payload()
        fact1 = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.FACT)[0][0].raw_payload()
        card1 = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.DESIGN)[0][0].raw_payload()
        assert [f["form_key"] for f in ent1["forms"]] == [fk_child, fk_child]
        assert fact1["form_key"] == fk_child and card1["form_key"] == fk_child

    # 3. Warm MR-9B Gen 2 reuses BOTH EXTRACT and DESIGN with 0 extra LLM calls!
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="warm")
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id, settings_id=head.settings_id, request_key="req-mr9b-warm",
            source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        ref.plan_scopes(tx, gen2, snap)
    await _drain_ref_tasks(harness, ref)
    assert calls[LLMResponseKind.ILLUSTRATION_EXTRACT] == 1
    assert calls[LLMResponseKind.ILLUSTRATION_DESIGN] == 1
    with harness.uow.read_transaction() as tx:
        ext2 = tx.illustrations.list_scopes(gen2.id, stage=IllustrationScopeStage.EXTRACT)[0]
        des2 = tx.illustrations.list_scopes(gen2.id, stage=IllustrationScopeStage.DESIGN)[0]
        assert ext2.summary.get("reused_from_scope_id") == ext1.id
        assert des2.summary.get("reused_from_scope_id") == des1.id


def test_mr25_alias_dedup_epithets_kinship_polar_and_nonhuman_window() -> None:
    """MR 2.5: household/kinship hint admission, epithet terms, kinship exact merges, polar cuts, and nonhuman window."""
    from linguary.application.illustration_reference import (
        _V2_CONTEXT_BLOCK_WINDOW,
        _V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
        _aggregate_cluster_hints,
        _build_person_glossary_index,
        _deterministic_v2_person_merges,
    )
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus

    term_concepts = [
        TermConcept(id="c-mr", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mr Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-mrs", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mrs Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-hp", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Harry Potter", status=TermStatus.APPROVED),
        TermConcept(id="c-mcg", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Professor McGonagall", status=TermStatus.APPROVED),
        TermConcept(id="c-ykw", book_id="b1", type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text="You-Know-Who", status=TermStatus.APPROVED),
        TermConcept(id="c-hwm", book_id="b1", type=ConceptType.TERM, canonical_source_text="He-Who-Must-Not-Be-Named", status=TermStatus.APPROVED),
        TermConcept(id="c-mixed", book_id="b1", type=ConceptType.TERM, canonical_source_text="Dark-Mark-Keeper", status=TermStatus.APPROVED),
        TermConcept(id="c-elf", book_id="b1", type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text="House-Elf", status=TermStatus.APPROVED),
        TermConcept(id="c-mug", book_id="b1", type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text="Muggle", status=TermStatus.APPROVED),
        TermConcept(id="c-pre", book_id="b1", type=ConceptType.TERM, canonical_source_text="Prefect", status=TermStatus.APPROVED),
    ]
    mentions = [
        {"mention_key": "mr1", "name": "Mr Dursley", "entity_kind": "person", "position_key": format_position_key(0, 1, 0)},
        {"mention_key": "mr2", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Uncle Vernon", "position_key": format_position_key(0, 5, 0)},
        {"mention_key": "mrs1", "name": "Mrs Dursley", "entity_kind": "person", "position_key": format_position_key(0, 2, 0)},
        {"mention_key": "mrs2", "name": "Mrs Dursley", "entity_kind": "person", "alias_of_hint": "Aunt Petunia", "position_key": format_position_key(0, 7, 0)},
        {"mention_key": "uv1", "name": "Uncle Vernon", "entity_kind": "person", "position_key": format_position_key(1, 1, 0)},
        {"mention_key": "uv2", "name": "Uncle Vernon", "entity_kind": "person", "alias_of_hint": "Mr Dursley", "position_key": format_position_key(1, 8, 0)},
        {"mention_key": "ap1", "name": "Aunt Petunia", "entity_kind": "person", "position_key": format_position_key(1, 2, 0)},
        {"mention_key": "ap2", "name": "Aunt Petunia", "entity_kind": "person", "position_key": format_position_key(1, 9, 0)},
        {"mention_key": "am1", "name": "Auntie Marge", "entity_kind": "person", "position_key": format_position_key(1, 3, 0)},
        {"mention_key": "am2", "name": "Auntie Marge", "entity_kind": "person", "position_key": format_position_key(1, 12, 0)},
        {"mention_key": "ykw1", "name": "You-Know-Who", "entity_kind": "person", "position_key": format_position_key(0, 10, 0)},
        {"mention_key": "ykw2", "name": "You-Know-Who", "entity_kind": "person", "position_key": format_position_key(1, 10, 0)},
        {"mention_key": "hwm1", "name": "He-Who-Must-Not-Be-Named", "entity_kind": "person", "position_key": format_position_key(0, 11, 0)},
        {"mention_key": "hwm2", "name": "He-Who-Must-Not-Be-Named", "entity_kind": "person", "position_key": format_position_key(1, 11, 0)},
        {"mention_key": "mix1", "name": "Dark-Mark-Keeper", "entity_kind": "person", "position_key": format_position_key(0, 12, 0)},
        {"mention_key": "mix2", "name": "Dark-Mark-Keeper", "entity_kind": "object", "position_key": format_position_key(0, 13, 0)},
        {"mention_key": "elf1", "name": "House-Elf", "entity_kind": "person", "position_key": format_position_key(0, 14, 0)},
        {"mention_key": "elf2", "name": "House-Elf", "entity_kind": "person", "position_key": format_position_key(1, 14, 0)},
        {"mention_key": "mug1", "name": "Muggle", "entity_kind": "person", "position_key": format_position_key(0, 15, 0)},
        {"mention_key": "mug2", "name": "Muggle", "entity_kind": "person", "position_key": format_position_key(1, 15, 0)},
        {"mention_key": "pre1", "name": "Prefect", "entity_kind": "person", "position_key": format_position_key(0, 16, 0)},
        {"mention_key": "pre2", "name": "Prefect", "entity_kind": "person", "position_key": format_position_key(1, 16, 0)},
        {"mention_key": "hp1", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(0, 20, 0)},
        {"mention_key": "hp2", "name": "Harry", "entity_kind": "person", "alias_of_hint": "Harry Potter", "position_key": format_position_key(0, 21, 0)},
        {"mention_key": "hp-james", "name": "Harry", "entity_kind": "person", "alias_of_hint": "James Potter", "position_key": format_position_key(0, 22, 0)},
        {"mention_key": "mcg1", "name": "Professor McGonagall", "entity_kind": "person", "position_key": format_position_key(0, 30, 0)},
        {"mention_key": "mcg2", "name": "Professor McGonagall", "entity_kind": "person", "alias_of_hint": "tabby cat", "position_key": format_position_key(0, 31, 0)},
    ]
    p_links, p_amb, p_amb_s, p_tok = _build_person_glossary_index(term_concepts, (), mentions)
    assert p_links["you-know-who"] == "c-ykw" and p_links["he-who-must-not-be-named"] == "c-hwm"
    assert "dark-mark-keeper" not in p_links and "house-elf" not in p_links
    assert "muggle" not in p_links and "prefect" not in p_links

    # Separate checks: conflicting kinship hints, opposite-polarity hints, and conflicting kinship_exact hints stay unmerged.
    for guarded_pair in (
        [
            {"mention_key": "c1", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Uncle Vernon"},
            {"mention_key": "c2", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Uncle Arthur"},
        ],
        [
            {"mention_key": "p1", "name": "Mr Dursley", "entity_kind": "person"},
            {"mention_key": "p2", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Aunt Petunia"},
        ],
        [
            {"mention_key": "u1", "name": "Uncle Vernon", "entity_kind": "person", "alias_of_hint": "Mr Dursley"},
            {"mention_key": "u2", "name": "Uncle Vernon", "entity_kind": "person", "alias_of_hint": "Mr Smith"},
        ],
    ):
        g_anc, _ = _deterministic_v2_person_merges(
            guarded_pair, glossary_links=p_links, ambiguous_glossary_keys=p_amb,
            ambiguous_stripped=p_amb_s, person_token_concepts=p_tok,
        )
        assert not g_anc

    # Household bucket also merges Uncle Vernon hint when Uncle Vernon resolves to a separate Vernon Dursley concept!
    mr_with_vernon_links = {**p_links, "vernon dursley": "c-vernon", "uncle vernon": "c-vernon", "vernon": "c-vernon"}
    mr_sep_anc, _ = _deterministic_v2_person_merges(
        [
            {"mention_key": "m1", "name": "Mr Dursley", "entity_kind": "person"},
            {"mention_key": "m2", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Uncle Vernon"},
        ],
        glossary_links=mr_with_vernon_links, ambiguous_glossary_keys=p_amb,
        ambiguous_stripped=p_amb_s, person_token_concepts={**p_tok, "vernon": {"c-vernon"}},
    )
    assert mr_sep_anc["m1"] == mr_sep_anc["m2"]

    person_mentions = [m for m in mentions if m["entity_kind"] == "person"]
    anchors, _edges = _deterministic_v2_person_merges(
        person_mentions, glossary_links=p_links, ambiguous_glossary_keys=p_amb,
        ambiguous_stripped=p_amb_s, person_token_concepts=p_tok,
    )
    assert anchors["mr1"] == anchors["mr2"]
    assert anchors["mrs1"] == anchors["mrs2"]
    assert anchors["uv1"] == anchors["uv2"] and anchors["ap1"] == anchors["ap2"] and anchors["am1"] == anchors["am2"]
    assert anchors["ykw1"] == anchors["ykw2"] and anchors["hwm1"] == anchors["hwm2"]
    assert anchors["hp1"] == anchors["hp2"] and "hp-james" not in anchors
    assert anchors["mcg1"] == anchors["mcg2"]
    for unmerged in ("mix1", "elf1", "elf2", "mug1", "mug2", "pre1", "pre2"):
        assert unmerged not in anchors

    # Aggregated hints carry member hints onto anchor without adding redundant self-hints.
    hints = _aggregate_cluster_hints(person_mentions, anchors, {m["mention_key"]: m for m in person_mentions})
    assert hints[anchors["mr1"]] == "Uncle Vernon"
    assert hints[anchors["mrs1"]] == "Aunt Petunia"
    assert hints[anchors["uv1"]] == "Mr Dursley"
    assert hints[anchors["mcg1"]] == "tabby cat"
    assert anchors["hp1"] not in hints

    # Polar conflicts cut (Mr/Mrs, Miss/Mr, Uncle/Aunt) while same-polarity & unpolarized stay allowed.
    polar_mentions = [
        {"mention_key": "p-mr", "name": "Mr Potter", "entity_kind": "person", "position_key": format_position_key(0, 1, 0)},
        {"mention_key": "p-mrs", "name": "Mrs Potter", "entity_kind": "person", "position_key": format_position_key(0, 2, 0)},
        {"mention_key": "p-miss", "name": "Miss Potter", "entity_kind": "person", "position_key": format_position_key(0, 3, 0)},
        {"mention_key": "p-unc", "name": "Uncle Dursley", "entity_kind": "person", "position_key": format_position_key(0, 4, 0)},
        {"mention_key": "p-aunt", "name": "Aunt Dursley", "entity_kind": "person", "position_key": format_position_key(0, 5, 0)},
        {"mention_key": "p-ver", "name": "Vernon Dursley", "entity_kind": "person", "position_key": format_position_key(0, 6, 0)},
        {"mention_key": "p-mrd", "name": "Mr Dursley", "entity_kind": "person", "position_key": format_position_key(0, 7, 0)},
    ]
    polar_pairs = build_alias_candidate_pairs(polar_mentions)
    assert ("p-mr", "p-mrs") not in polar_pairs
    assert ("p-miss", "p-mr") not in polar_pairs
    assert ("p-aunt", "p-unc") not in polar_pairs
    assert ("p-mrd", "p-ver") in polar_pairs

    # Cluster-aggregated form.family human<->nonhuman filter:
    # - Harry Potter's cluster gets family="human" from hp-early while hp-far (form=None) is >15 blocks from tabby cat -> CUT!
    # - Local <=15 blocks (tabby cat blk 2 <-> McGonagall blk 15) -> KEPT!
    # - Far/cross-chapter WITH linking hint (cat-hint -> McGonagall) -> KEPT, while cat-hint <-> Harry Potter -> CUT!
    # - Nonhuman<->nonhuman (tabby cat <-> the cat) -> KEPT!
    nh_mentions = [
        {"mention_key": "cat-near", "name": "tabby cat", "entity_kind": "person", "position_key": format_position_key(0, 2, 0), "form": {"form_key": "fk-t", "family": "nonhuman", "form_class_en": "tabby cat"}},
        {"mention_key": "cat-2", "name": "the cat", "entity_kind": "person", "position_key": format_position_key(0, 10, 0), "form": {"form_key": "fk-c", "family": "nonhuman", "form_class_en": "cat"}},
        {"mention_key": "mcg-tr", "name": "Professor McGonagall", "entity_kind": "person", "position_key": format_position_key(0, 15, 0), "form": {"form_key": "fk-w", "family": "human", "form_class_en": "woman"}},
        {"mention_key": "hp-early", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(0, 50, 0), "form": {"form_key": "fk-b", "family": "human", "form_class_en": "boy"}},
        {"mention_key": "hp-ch1", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(1, 2, 0)},
        {"mention_key": "cat-hint", "name": "tabby cat", "entity_kind": "person", "alias_of_hint": "Professor McGonagall", "position_key": format_position_key(1, 60, 0), "form": {"form_key": "fk-t", "family": "nonhuman", "form_class_en": "tabby cat"}},
    ]
    nh_pairs = build_alias_candidate_pairs(
        nh_mentions,
        pre_merged_anchors={"hp-early": "hp-early", "hp-ch1": "hp-early"},
        cluster_aware_context=True,
        context_block_window=_V2_CONTEXT_BLOCK_WINDOW,
        context_neighbors_low_signal=_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
    )
    assert ("cat-near", "mcg-tr") in nh_pairs
    assert ("cat-2", "mcg-tr") in nh_pairs
    assert ("cat-2", "cat-near") in nh_pairs
    assert ("cat-hint", "mcg-tr") in nh_pairs
    assert ("cat-near", "hp-early") not in nh_pairs
    assert ("cat-hint", "hp-early") not in nh_pairs


def test_mr25_hp1_fixture_reduction_ge_35_percent_zero_dups_and_full_resolution() -> None:
    """MR 2.5 on HP1 ch1-2 fixture: >=35% pair cut vs post-MR2 baseline, 0 target dups, 0 false merges, 100% main resolution."""
    from collections import Counter

    from linguary.application.illustration_reference import (
        _V2_CONTEXT_BLOCK_WINDOW,
        _V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
        _aggregate_cluster_hints,
        _build_person_glossary_index,
        _deterministic_v2_person_merges,
        _merge_zero_fact_orphan_clusters,
    )
    from linguary.application.illustration_source import SectionManifestEntry
    from linguary.application.llm_dto import GlossaryCandidateResponse, NarrativeAnalysisResponse
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus

    mentions: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    truth: dict[str, str] = {}
    seq = 0

    def _add(sec: int, blk: int, name: str, gt: str, *, hint: str | None = None, fact: str | None = None, form: dict[str, Any] | None = None) -> None:
        nonlocal seq
        seq += 1
        mk = f"extract:p{sec:04d}::m-{seq:04d}"
        m: dict[str, Any] = {
            "mention_key": mk, "name": name, "entity_kind": "person", "alias_of_hint": hint,
            "quote": f"{name} in ch {sec + 1} blk {blk}.", "position_key": format_position_key(sec, blk, 0),
        }
        if form is not None:
            m["form"] = form
        mentions.append(m)
        truth[mk] = gt
        if fact:
            facts.append({"fact_id": f"f-{seq:04d}", "subject_mention_key": mk, "temporal_scope": "permanent", "description_ru": fact, "position_key": m["position_key"]})

    h_man = {"form_key": "fk-man", "family": "human", "form_class_en": "man", "age_band": "adult"}
    h_wom = {"form_key": "fk-wom", "family": "human", "form_class_en": "woman", "age_band": "adult"}
    h_boy = {"form_key": "fk-boy", "family": "human", "form_class_en": "boy", "age_band": "child"}
    h_inf = {"form_key": "fk-inf", "family": "human", "form_class_en": "baby", "age_band": "infant"}
    nh_tabby = {"form_key": "fk-tabby", "family": "nonhuman", "form_class_en": "tabby cat", "age_band": None}
    nh_cat = {"form_key": "fk-cat", "family": "nonhuman", "form_class_en": "cat", "age_band": None}
    nh_snake = {"form_key": "fk-snake", "family": "nonhuman", "form_class_en": "boa constrictor", "age_band": None}

    # Chapter 1 (HP1 ch1)
    _add(0, 1, "Mr Dursley", "vernon", fact="Крупный мужчина с усами", form=h_man)
    _add(0, 2, "Mrs Dursley", "petunia", fact="Худая блондинка", form=h_wom)
    _add(0, 3, "Dudley", "dudley", form=h_inf)
    _add(0, 5, "tabby cat", "mcgonagall", fact="Полосатая кошка", form=nh_tabby)
    _add(0, 14, "Mr Dursley", "vernon", hint="Uncle Vernon")
    _add(0, 18, "tiny old man", "tiny_old_man", fact="Фиолетовый плащ", form=h_man)
    _add(0, 20, "Muggle", "muggle_1")
    _add(0, 22, "You-Know-Who", "voldemort")
    _add(0, 25, "Mr Dursley", "vernon", hint="Uncle Vernon")
    _add(0, 30, "Mrs Dursley", "petunia", hint="Aunt Petunia")
    _add(0, 32, "Dursley", "vernon", hint="Vernon Dursley")
    _add(0, 36, "tabby cat", "mcgonagall", form=nh_tabby)
    _add(0, 42, "Mr Dursley", "vernon", hint="Uncle Vernon")
    _add(0, 44, "Mrs Dursley", "petunia")
    _add(0, 48, "James Potter", "james")
    _add(0, 55, "Albus Dumbledore", "dumbledore", fact="Серебристая борода", form=h_man)
    _add(0, 58, "the old man", "dumbledore", form=h_man)
    _add(0, 62, "the cat", "mcgonagall", form=nh_cat)
    _add(0, 66, "Professor McGonagall", "mcgonagall", fact="Тугой пучок", form=h_wom)
    _add(0, 72, "Dumbledore", "dumbledore")
    _add(0, 74, "McGonagall", "mcgonagall")
    _add(0, 76, "You-Know-Who", "voldemort")
    _add(0, 82, "the giant", "hagrid", fact="Густая чёрная борода", form=h_man)
    _add(0, 85, "Rubeus Hagrid", "hagrid", form=h_man)
    _add(0, 88, "Hagrid", "hagrid")
    _add(0, 92, "Harry Potter", "harry", fact="Шрам-молния", form=h_inf)
    _add(0, 95, "Harry", "harry")
    _add(0, 98, "Harry", "james", hint="James Potter")
    _add(0, 100, "Prefect", "prefect_1")
    # Chapter 2 (HP1 ch2)
    _add(1, 2, "Aunt Petunia", "petunia", form=h_wom)
    _add(1, 4, "Harry", "harry", fact="Чёрные волосы", form=h_boy)
    _add(1, 6, "Dudley", "dudley", form=h_boy)
    _add(1, 8, "Uncle Vernon", "vernon", form=h_man)
    _add(1, 14, "Aunt Petunia", "petunia", hint="Mrs Dursley")
    _add(1, 16, "Uncle Vernon", "vernon", hint="Mr Dursley")
    _add(1, 20, "the boy", "harry", form=h_boy)
    _add(1, 24, "Dudley Dursley", "dudley")
    _add(1, 28, "Dursley", "dudley", hint="Dudley Dursley")
    _add(1, 35, "Uncle Vernon", "vernon")
    _add(1, 38, "Aunt Petunia", "petunia")
    _add(1, 44, "Mrs Figg", "figg", form=h_wom)
    _add(1, 50, "Piers Polkiss", "piers", form=h_boy)
    _add(1, 55, "Muggle", "muggle_2")
    _add(1, 58, "Prefect", "prefect_2")
    _add(1, 64, "You-Know-Who", "voldemort")
    _add(1, 72, "boa constrictor", "snake", fact="Огромный удав", form=nh_snake)
    _add(1, 80, "the snake", "snake", form=nh_snake)
    _add(1, 84, "Harry Potter", "harry")
    _add(1, 90, "Uncle Vernon", "vernon")
    _add(1, 95, "Aunt Petunia", "petunia")

    term_concepts = [
        TermConcept(id="c-hp", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Harry Potter", status=TermStatus.APPROVED),
        TermConcept(id="c-mr", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mr Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-mrs", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mrs Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-mcg", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Professor McGonagall", status=TermStatus.APPROVED),
        TermConcept(id="c-dumb", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Albus Dumbledore", status=TermStatus.APPROVED),
        TermConcept(id="c-hag", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Rubeus Hagrid", status=TermStatus.APPROVED),
        TermConcept(id="c-dud", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Dudley Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-ykw", book_id="b1", type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text="You-Know-Who", status=TermStatus.APPROVED),
        TermConcept(id="c-mug", book_id="b1", type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text="Muggle", status=TermStatus.APPROVED),
        TermConcept(id="c-pre", book_id="b1", type=ConceptType.TERM, canonical_source_text="Prefect", status=TermStatus.APPROVED),
    ]
    entries = (
        SectionManifestEntry(
            section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
            narrative=NarrativeAnalysisResponse("Style", "Summary", glossary_candidates=tuple(
                GlossaryCandidateResponse(n, ConceptType.PERSON, n, 0.9, False)
                for n in ("Harry", "Dumbledore", "McGonagall", "Hagrid", "Dudley")
            )),
        ),
    )
    fc = Counter(f["subject_mention_key"] for f in facts)
    mbk = {m["mention_key"]: m for m in mentions}

    p_links, p_amb, p_amb_s, p_tok = _build_person_glossary_index(term_concepts, entries, mentions)
    pm_new, det_new = _deterministic_v2_person_merges(
        mentions, glossary_links=p_links, ambiguous_glossary_keys=p_amb,
        ambiguous_stripped=p_amb_s, person_token_concepts=p_tok, fact_counts=fc, group_by_concept=True,
    )
    pairs_new = build_alias_candidate_pairs(
        mentions, glossary_links=p_links, fact_counts=fc, pre_merged_anchors=pm_new,
        exclude_generic_cross_chapter=True, cluster_aware_context=True,
        context_block_window=_V2_CONTEXT_BLOCK_WINDOW, context_neighbors_low_signal=_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
    )

    # Pre-MR2.5 baseline on the identical fixture had 169 pairs; MR 2.5 cuts >=35% (observed 91 pairs, -46.2%).
    assert len(pairs_new) <= int(169 * 0.65), len(pairs_new)
    dup_names = {mbk[a]["name"] for a, b in pairs_new if mbk[a]["name"] == mbk[b]["name"]}
    assert not (dup_names & {"Mr Dursley", "Mrs Dursley", "Uncle Vernon", "Aunt Petunia", "You-Know-Who"})
    assert {"Muggle", "Prefect", "Dursley"} <= dup_names
    assert not any({mbk[a]["name"], mbk[b]["name"]} == {"Mr Dursley", "Mrs Dursley"} for a, b in pairs_new)
    assert not any({mbk[a]["name"], mbk[b]["name"]} == {"tabby cat", "Harry Potter"} for a, b in pairs_new)

    hints = _aggregate_cluster_hints(mentions, pm_new, mbk)
    mr_anc = next(k for k, m in mbk.items() if m["name"] == "Mr Dursley" and pm_new.get(k, k) == k)
    mrs_anc = next(k for k, m in mbk.items() if m["name"] == "Mrs Dursley" and pm_new.get(k, k) == k)
    assert hints[mr_anc] == "Uncle Vernon" and hints[mrs_anc] == "Aunt Petunia"

    assert all(truth[a] == truth[b] for a, b in det_new)
    same = list(det_new) + [(a, b) for a, b in pairs_new if truth[a] == truth[b]]
    diff = [(a, b) for a, b in pairs_new if truth[a] != truth[b]]
    clusters = _merge_zero_fact_orphan_clusters(
        resolve_verdict_graph_clusters([m["mention_key"] for m in mentions], same_edges=same, diff_edges=diff),
        mbk, fc, diff,
    )
    assert all(len({truth[k] for k in c}) == 1 for c in clusters)
    for main_gt in ("harry", "vernon", "petunia", "dudley", "mcgonagall", "dumbledore", "hagrid", "voldemort", "snake"):
        assert sum(1 for c in clusters if main_gt in {truth[k] for k in c}) == 1


def test_mr25_nonhuman_form_consolidation_in_canonicalize_timeline_without_changing_build_form_key() -> None:
    """MR 2.5: consolidate refined+base nonhuman forms strictly in _canonicalize_form_timeline without touching build_form_key."""
    from linguary.application.illustration_reference import _canonicalize_form_timeline, _card_inputs
    from linguary.domain.illustration_appearance import FORM_KEY_RULES_VERSION, build_form_key

    assert FORM_KEY_RULES_VERSION == 2
    fk_tabby = build_form_key("nonhuman", "tabby cat", None)
    fk_large_tabby = build_form_key("nonhuman", "large tabby cat", None)
    fk_cat = build_form_key("nonhuman", "cat", None)
    fk_owl = build_form_key("nonhuman", "owl", None)
    fk_sea_lion = build_form_key("nonhuman", "sea lion", None)
    fk_large_sea_lion = build_form_key("nonhuman", "large sea lion", None)
    fk_lion = build_form_key("nonhuman", "lion", None)
    fk_woman = build_form_key("human", "woman", "adult")
    assert fk_tabby != fk_cat and fk_sea_lion != fk_lion

    # 1. tabby cat + cat + woman -> 2 cards (woman + cat-keyed "tabby cat"), permanent fact preserved on consolidated card.
    norm, mkeys, _, cards, _ = _canonicalize_form_timeline([
        ("m1", {"form_key": fk_tabby, "family": "nonhuman", "form_class_en": "tabby cat", "age_band": None, "known_at_position_key": "000000:000001:00000000"}),
        ("m2", {"form_key": fk_cat, "family": "nonhuman", "form_class_en": "cat", "age_band": None, "known_at_position_key": "000000:000010:00000000"}),
        ("m3", {"form_key": fk_woman, "family": "human", "form_class_en": "woman", "age_band": "adult", "known_at_position_key": "000000:000012:00000000"}),
    ])
    assert set(cards) == {fk_cat, fk_woman}
    assert cards[fk_cat]["form_class_en"] == "tabby cat"
    assert mkeys == {"m1": fk_cat, "m2": fk_cat, "m3": fk_woman}
    assert [f["form_class_en"] for f in norm[:2]] == ["tabby cat", "tabby cat"]

    # _card_inputs on legacy unconsolidated forms remaps pre-consolidation fk_tabby fact into consolidated card!
    legacy_ent = {
        "canonical_name": "Professor McGonagall", "aliases": [],
        "forms": [
            {"form_key": fk_tabby, "family": "nonhuman", "form_class_en": "tabby cat", "age_band": None, "known_at_position_key": "000000:000001:00000000"},
            {"form_key": fk_cat, "family": "nonhuman", "form_class_en": "cat", "age_band": None, "known_at_position_key": "000000:000010:00000000"},
        ],
    }
    legacy_facts = [
        {"fact_id": "f-mark", "temporal_scope": "permanent", "form_key": fk_tabby, "position_key": "000000:000001:00000000", "slots": ["mark"], "operation": "set", "description_en": "Square markings around eyes"},
    ]
    card_reqs = _card_inputs(legacy_ent, legacy_facts, "ink_watercolor")
    assert len(card_reqs) == 1
    assert card_reqs[0][1]["form_key"] == fk_cat and card_reqs[0][1]["form_class_en"] == "tabby cat"
    assert [f["description_en"] for f in card_reqs[0][1]["facts"]] == ["Square markings around eyes"]

    # 2. Reverse order (cat before tabby cat) and 3-step chain (large tabby cat + tabby cat + cat) keep richest class & base key.
    _, _, _, rev_cards, _ = _canonicalize_form_timeline([
        ("m1", {"form_key": fk_cat, "family": "nonhuman", "form_class_en": "cat", "age_band": None, "known_at_position_key": "000000:000001:00000000"}),
        ("m2", {"form_key": fk_tabby, "family": "nonhuman", "form_class_en": "tabby cat", "age_band": None, "known_at_position_key": "000000:000005:00000000"}),
        ("m3", {"form_key": fk_large_tabby, "family": "nonhuman", "form_class_en": "large tabby cat", "age_band": None, "known_at_position_key": "000000:000008:00000000"}),
    ])
    assert list(rev_cards) == [fk_cat]
    assert rev_cards[fk_cat]["form_class_en"] == "large tabby cat"
    assert rev_cards[fk_cat]["known_at_position_key"] == "000000:000001:00000000"

    # 3. Compound species (sea lion vs lion) and different species (owl vs cat) NEVER merge;
    #    large sea lion + sea lion consolidates to sea lion without collapsing to lion.
    _, _, _, sp_cards, _ = _canonicalize_form_timeline([
        ("s1", {"form_key": fk_sea_lion, "family": "nonhuman", "form_class_en": "sea lion", "age_band": None, "known_at_position_key": "000000:000001:00000000"}),
        ("s2", {"form_key": fk_large_sea_lion, "family": "nonhuman", "form_class_en": "large sea lion", "age_band": None, "known_at_position_key": "000000:000002:00000000"}),
        ("s3", {"form_key": fk_lion, "family": "nonhuman", "form_class_en": "lion", "age_band": None, "known_at_position_key": "000000:000003:00000000"}),
        ("s4", {"form_key": fk_owl, "family": "nonhuman", "form_class_en": "owl", "age_band": None, "known_at_position_key": "000000:000004:00000000"}),
        ("s5", {"form_key": fk_cat, "family": "nonhuman", "form_class_en": "cat", "age_band": None, "known_at_position_key": "000000:000005:00000000"}),
    ])
    assert set(sp_cards) == {fk_sea_lion, fk_lion, fk_owl, fk_cat}
    assert sp_cards[fk_sea_lion]["form_class_en"] == "large sea lion"

    # 4. Single refined form without base form keeps its original form_key untouched.
    _, _, _, single_cards, _ = _canonicalize_form_timeline([
        ("o1", {"form_key": fk_tabby, "family": "nonhuman", "form_class_en": "tabby cat", "age_band": None, "known_at_position_key": "000000:000001:00000000"}),
    ])
    assert list(single_cards) == [fk_tabby] and single_cards[fk_tabby]["form_class_en"] == "tabby cat"


def test_mr25_regression_named_animal_title_surnames_kinship_conflicts_and_foreign_household_hint() -> None:
    """MR 2.5 review fixes: named animal form=None<->nonhuman, title surnames, kinship hint conflicts, and foreign hint_cid."""
    from linguary.application.illustration_reference import (
        _V2_CONTEXT_BLOCK_WINDOW,
        _V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
        _build_person_glossary_index,
        _deterministic_v2_person_merges,
        _is_titled_single_name,
        _parse_person_name_parts,
        _title_polarity,
    )
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus

    # 1. Named animal with form=None <-> form=nonhuman across chapters must NOT be excluded as human<->nonhuman.
    animal_mentions = [
        {"mention_key": "hed-0", "name": "Hedwig", "entity_kind": "person", "position_key": format_position_key(0, 1, 0)},
        {"mention_key": "hed-1", "name": "Hedwig the owl", "entity_kind": "person", "position_key": format_position_key(1, 50, 0),
         "form": {"form_key": "fk-owl", "family": "nonhuman", "form_class_en": "owl"}},
        {"mention_key": "asl-0", "name": "Aslan", "entity_kind": "person", "position_key": format_position_key(0, 2, 0)},
        {"mention_key": "asl-1", "name": "Great Lion Aslan", "entity_kind": "person", "position_key": format_position_key(1, 60, 0),
         "form": {"form_key": "fk-lion", "family": "nonhuman", "form_class_en": "lion"}},
        {"mention_key": "hp-0", "name": "Harry Potter", "entity_kind": "person", "position_key": format_position_key(0, 3, 0),
         "form": {"form_key": "fk-boy", "family": "human", "form_class_en": "boy"}},
    ]
    animal_pairs = build_alias_candidate_pairs(
        animal_mentions,
        cluster_aware_context=True,
        context_block_window=_V2_CONTEXT_BLOCK_WINDOW,
        context_neighbors_low_signal=_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
    )
    assert ("hed-0", "hed-1") in animal_pairs
    assert ("asl-0", "asl-1") in animal_pairs

    # 2. Title-like surnames (King/Queen/Prince/Lord/Master) stay unpolarized & non-household; leading Mr/Mrs King keep polarity.
    for surname_name in ("Mary King", "John Queen", "Alice Prince", "Sarah Lord", "Clara Master"):
        assert _title_polarity(_parse_person_name_parts(surname_name)[1]) is None
        assert not _is_titled_single_name(surname_name, kinship=False)
    assert _title_polarity(_parse_person_name_parts("Mr King")[1]) == "m"
    assert _title_polarity(_parse_person_name_parts("Mrs King")[1]) == "f"
    assert _is_titled_single_name("Mr King", kinship=False)
    assert _is_titled_single_name("Mrs King", kinship=False)
    assert _title_polarity(_parse_person_name_parts("Mr and Mrs Dursley")[1]) is None
    assert not _is_titled_single_name("Mr and Mrs Dursley", kinship=False)

    surname_mentions = [
        {"mention_key": "mk", "name": "Mary King", "entity_kind": "person", "position_key": format_position_key(0, 1, 0)},
        {"mention_key": "am", "name": "Aunt Mary", "entity_kind": "person", "position_key": format_position_key(0, 2, 0)},
        {"mention_key": "jq", "name": "John Queen", "entity_kind": "person", "position_key": format_position_key(0, 3, 0)},
        {"mention_key": "uj", "name": "Uncle John", "entity_kind": "person", "position_key": format_position_key(0, 4, 0)},
        {"mention_key": "ap", "name": "Alice Prince", "entity_kind": "person", "position_key": format_position_key(0, 5, 0)},
        {"mention_key": "ma", "name": "Miss Alice", "entity_kind": "person", "position_key": format_position_key(0, 6, 0)},
        {"mention_key": "mrk", "name": "Mr King", "entity_kind": "person", "alias_of_hint": "King", "position_key": format_position_key(0, 7, 0)},
        {"mention_key": "mrsk", "name": "Mrs King", "entity_kind": "person", "alias_of_hint": "King", "position_key": format_position_key(0, 8, 0)},
    ]
    surname_pairs = build_alias_candidate_pairs(surname_mentions)
    assert ("am", "mk") in surname_pairs
    assert ("jq", "uj") in surname_pairs
    assert ("ap", "ma") in surname_pairs
    assert ("mrk", "mrsk") not in surname_pairs

    mk_concepts = [TermConcept(id="c-mk", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mary King", status=TermStatus.APPROVED)]
    mk_mentions = [
        {"mention_key": "mk1", "name": "Mary King", "entity_kind": "person"},
        {"mention_key": "mk2", "name": "Mary King", "entity_kind": "person", "alias_of_hint": "Uncle Bob"},
    ]
    mk_links, mk_amb, mk_amb_s, mk_tok = _build_person_glossary_index(mk_concepts, (), mk_mentions)
    mk_anc, _ = _deterministic_v2_person_merges(
        mk_mentions, glossary_links=mk_links, ambiguous_glossary_keys=mk_amb,
        ambiguous_stripped=mk_amb_s, person_token_concepts=mk_tok,
    )
    assert not mk_anc

    # 3a. Conflicting or rejected hints in a kinship bucket drop the entire bucket (including unhinted mentions).
    for kinship_case in (
        [
            {"mention_key": "uj1", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Mr Smith"},
            {"mention_key": "uj2", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj3", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Mr Brown"},
            {"mention_key": "uj4", "name": "Uncle John", "entity_kind": "person"},
        ],
        [
            {"mention_key": "uj1", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Mr King"},
            {"mention_key": "uj2", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj3", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Mr Prince"},
            {"mention_key": "uj4", "name": "Uncle John", "entity_kind": "person"},
        ],
        [
            {"mention_key": "uj1", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj2", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj3", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Aunt Mary"},
        ],
        [
            {"mention_key": "uj1", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj2", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj3", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Robert Brown"},
        ],
    ):
        k_anc, _ = _deterministic_v2_person_merges(kinship_case, glossary_links={})
        assert not k_anc

    # Consistent kinship household hint still merges cleanly.
    k_ok, _ = _deterministic_v2_person_merges(
        [
            {"mention_key": "uj1", "name": "Uncle John", "entity_kind": "person"},
            {"mention_key": "uj2", "name": "Uncle John", "entity_kind": "person", "alias_of_hint": "Mr Smith"},
        ],
        glossary_links={},
    )
    assert k_ok["uj1"] == k_ok["uj2"]

    # 3b. Household bucket rejects kinship hint resolving to a foreign concept (Arthur Weasley) while keeping Vernon Dursley.
    hh_concepts = [
        TermConcept(id="c-mr", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Mr Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-vernon", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Vernon Dursley", status=TermStatus.APPROVED),
        TermConcept(id="c-arthur", book_id="b1", type=ConceptType.PERSON, canonical_source_text="Arthur Weasley", status=TermStatus.APPROVED),
    ]
    hh_links, hh_amb, hh_amb_s, hh_tok = _build_person_glossary_index(hh_concepts, (), ())
    foreign_anc, _ = _deterministic_v2_person_merges(
        [
            {"mention_key": "m1", "name": "Mr Dursley", "entity_kind": "person"},
            {"mention_key": "m2", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Uncle Arthur"},
        ],
        glossary_links=hh_links, ambiguous_glossary_keys=hh_amb,
        ambiguous_stripped=hh_amb_s, person_token_concepts=hh_tok,
    )
    assert not foreign_anc

    same_surname_anc, _ = _deterministic_v2_person_merges(
        [
            {"mention_key": "m1", "name": "Mr Dursley", "entity_kind": "person"},
            {"mention_key": "m2", "name": "Mr Dursley", "entity_kind": "person", "alias_of_hint": "Uncle Vernon"},
        ],
        glossary_links=hh_links, ambiguous_glossary_keys=hh_amb,
        ambiguous_stripped=hh_amb_s, person_token_concepts=hh_tok,
    )
    assert same_surname_anc["m1"] == same_surname_anc["m2"]


async def test_mr3_design_batch_packing_8_card_cap_singleton_fallback_and_wire_budget(tmp_path: Path) -> None:
    """MR 3: packs up to 8 cards in 39 760 B (incl. 0-fact persons), falls back to single v2 for 1 leftover card, and maps cN_fM back to canonical fact_id."""
    design_batches_seen: list[tuple[int, dict[str, Any]]] = []
    # 9 recurring heroes: heroes 1..7 have 1 permanent fact, heroes 8..9 have 0 facts (must NOT be dropped!).
    sections = [
        (
            f"sec-{i}", f"Chapter {i}",
            [(f"b-{i}", f"Hero{i:02d}, a tall figure with dark hair, walked. Hero{i:02d} turned.")],
        )
        for i in range(1, 10)
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            unit, = data["units"]
            blk, = unit["blocks"]
            hero_idx = int(blk["block_id"].split("-")[1])
            name = f"Hero{hero_idx:02d}"
            facts = (
                (IllustrationFactV2DTO(
                    f"f{hero_idx}", "m1", "permanent", "Тёмные волосы", "Dark hair",
                    ("hair",), "set", _evidence(blk, "dark hair"),
                ),)
                if hero_idx <= 7 else ()
            )
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        "m1", name, "person", None, _evidence(blk, name),
                        IllustrationFormEvidenceDTO("human", "figure", "adult", _evidence(blk, "a tall figure with dark hair")),
                    ),
                    IllustrationMentionV2DTO("m2", name, "person", None, _evidence(blk, name, 2), None),
                ),
                facts=facts, covered_source_unit_ids=(unit["source_unit_id"],), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        design_batches_seen.append((req.contract_version, data))
        assert _real_sizer().measure(req).size_bytes <= IllustrationPolicy().initial_target_bytes
        if "cards" in data:
            assert req.contract_version == 3
            items = []
            for card in data["cards"]:
                cid = card["card_id"]
                assert all(f["fact_id"].startswith(f"{cid}_") for f in card["facts"])
                parts = [
                    IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None)
                    for f in card["facts"]
                ]
                parts.append(IllustrationVisualPartDTO(("silhouette",), "Upright silhouette", "design_assumption", (), "Силуэт"))
                items.append(IllustrationDesignBatchItemDTO(cid, card["form_key"], tuple(parts)))
            return IllustrationDesignBatchV2Response(tuple(items))
        assert req.contract_version == 2
        parts = [
            IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None)
            for f in data["facts"]
        ]
        parts.append(IllustrationVisualPartDTO(("silhouette",), "Upright silhouette", "design_assumption", (), "Силуэт"))
        return IllustrationDesignV2Response(data["form_key"], tuple(parts))

    nine_dir = tmp_path / "nine"
    nine_dir.mkdir()
    harness = _seed_book_with_narrative(nine_dir, sections_blocks=sections, handler=_handler, book_id="book-mr3-pack9")
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    # 9 cards -> 1 batch of 8 (contract_version=3) + 1 singleton (contract_version=2) = 2 calls!
    assert len(design_batches_seen) == 2
    assert design_batches_seen[0][0] == 3 and [c["card_id"] for c in design_batches_seen[0][1]["cards"]] == [f"c{i}" for i in range(1, 9)]
    assert design_batches_seen[1][0] == 2 and "cards" not in design_batches_seen[1][1]

    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        assert gen is not None and gen.registry_sha256 is not None
        cards, total_cards = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.DESIGN)
        facts, _ = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.FACT)
        canonical_fact_ids = {f.item_key for f in facts}
        assert total_cards == 9 and len(cards) == 9
        source_fact_parts = 0
        for card in cards:
            pay = card.raw_payload()
            assert pay["schema_version"] == 2
            assert card.item_key == f"card:{pay['entity_id']}:{pay['form_key']}"
            for part in pay["parts"]:
                if part["origin"] == "source_fact":
                    source_fact_parts += 1
                    # Local cN_fM MUST be reverse-mapped back to canonical extract fact_id!
                    assert all(fid in canonical_fact_ids for fid in part["fact_ids"])
        assert source_fact_parts == 7  # 7 factful heroes + 2 zero-fact heroes kept!

    # Tight wire budget (computed dynamically between 2-card and 4-card batch sizes) forces multiple pages <= initial_target_bytes.
    from linguary.application.illustration_context import IllustrationContext
    from linguary.domain.illustration_appearance import build_form_key
    tight_batches: list[int] = []
    tight_sections = [
        (f"sec-{i}", f"Ch {i}", [(f"b-{i}", f"Actor{i:02d}, a slender figure with long woven scarf, stood. Actor{i:02d} sat.")])
        for i in range(1, 5)
    ]

    def _tight_handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            u, = data["units"]
            b, = u["blocks"]
            idx = int(b["block_id"].split("-")[1])
            nm = f"Actor{idx:02d}"
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", nm, "person", None, _evidence(b, nm), IllustrationFormEvidenceDTO("human", "figure", "adult", _evidence(b, "a slender figure with long woven scarf"))),
                    IllustrationMentionV2DTO("m2", nm, "person", None, _evidence(b, nm, 2), None),
                ),
                facts=(IllustrationFactV2DTO(f"f{idx}", "m1", "permanent", "Длинный шарф", "Long woven scarf", ("accessory",), "set", _evidence(b, "long woven scarf")),),
                covered_source_unit_ids=(u["source_unit_id"],), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        tight_batches.append(len(data["cards"]) if "cards" in data else 1)
        if "cards" in data:
            return IllustrationDesignBatchV2Response(tuple(
                IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], (
                    IllustrationVisualPartDTO(("accessory",), "Long woven scarf", "source_fact", (c["facts"][0]["fact_id"],), None),
                ))
                for c in data["cards"]
            ))
        return IllustrationDesignV2Response(data["form_key"], (
            IllustrationVisualPartDTO(("accessory",), "Long woven scarf", "source_fact", (data["facts"][0]["fact_id"],), None),
        ))

    fk_fig = build_form_key("human", "figure", "adult")

    def _probe_batch_bytes(n_cards: int) -> int:
        sample_cards = [
            {"card_id": f"c{i}", "form_key": fk_fig, "family": "human", "form_class_en": "figure",
             "age_band": "adult", "facts": [{"fact_id": f"c{i}_f1", "slots": ["accessory"], "operation": "set", "description_en": "Long woven scarf"}]}
            for i in range(1, n_cards + 1)
        ]
        return _real_sizer().measure(IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_DESIGN, stage=IllustrationScopeStage.DESIGN,
            input_payload={"style": "monochrome_ink", "cards": sample_cards},
            book_id="book-mr3-tight", conditions_id=None, policy=IllustrationPolicy(),
        )).size_bytes

    size_2, size_3 = _probe_batch_bytes(2), _probe_batch_bytes(3)
    assert size_2 < size_3
    tight_target = size_2 + 20
    tight_policy = IllustrationPolicy(max_request_bytes=tight_target + 1200, repair_reserve_bytes=1200)
    tight_dir = tmp_path / "tight"
    tight_dir.mkdir()
    h_tight = _seed_book_with_narrative(
        tight_dir, sections_blocks=tight_sections, handler=_tight_handler,
        policy=tight_policy, book_id="book-mr3-tight",
    )
    ref_t, gen_t = _create_and_plan(h_tight)
    await _drain_ref_tasks(h_tight, ref_t)
    assert len(tight_batches) >= 2 and sum(tight_batches) == 4
    design_reqs = [r for r in h_tight.client.requests if r.kind is LLMResponseKind.ILLUSTRATION_DESIGN]
    assert all(_real_sizer().measure(r).size_bytes <= tight_policy.initial_target_bytes for r in design_reqs)
    with h_tight.uow.read_transaction() as tx:
        assert tx.illustrations.get_generation(h_tight.book_id, gen_t).registry_sha256 is not None  # type: ignore[union-attr]


def test_mr3_design_batch_validation_card_id_set_cross_card_forbidden_names_and_clothing_ban(tmp_path: Path) -> None:
    """MR 3: batch validator enforces exact card_id set, form_key, card-local fact_ids, cross-card forbidden_names, and clothing ban."""
    from dataclasses import replace
    from linguary.application.illustration_reference import _build_design_batch_scope_spec, _build_design_scope_spec
    from linguary.domain.book_conditions import thaw

    harness = _seed_book_with_narrative(tmp_path, sections_blocks=[("sec-0", "Ch 1", [("b-0", "Hi.")])], handler=lambda _r, _n: None)
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)
    with harness.uow.read_transaction() as tx:
        rev = tx.illustrations.get_head(harness.book_id).settings_revision
        assert rev is not None

    ent1 = {"entity_id": "ent-1", "entity_kind": "person", "canonical_name": "Clara Vance", "aliases": ["Clara"]}
    ent2 = {"entity_id": "ent-2", "entity_kind": "person", "canonical_name": "Marcus Reed", "aliases": ["Marcus"]}
    req1 = {"form_key": "human:woman:adult", "family": "human", "form_class_en": "woman", "age_band": "adult", "style": "monochrome_ink",
            "facts": [{"fact_id": "f1", "slots": ["hair"], "operation": "set", "description_en": "Dark braided hair"}]}
    req2 = {"form_key": "human:man:adult", "family": "human", "form_class_en": "man", "age_band": "adult", "style": "monochrome_ink",
            "facts": [{"fact_id": "f1", "slots": ["face"], "operation": "set", "description_en": "Broad square jaw"}]}
    s1 = _build_design_scope_spec(entity=ent1, request_input=req1, revision=rev, route_id="r", design_cutoff="000000:000000:00000001", fact_aliases={"f1": "extract:p0000::f1"})
    s2 = _build_design_scope_spec(entity=ent2, request_input=req2, revision=rev, route_id="r", design_cutoff="000000:000000:00000002", fact_aliases={"f1": "extract:p0000::f2"})
    batch_spec = _build_design_batch_scope_spec(
        scope_key="design:b0000",
        entries=[{**thaw(s.summary), "card_key": s.scope_key, "card_input_sha256": s.input_sha256} for s in (s1, s2)],
        depth=0, revision=rev, route_id="r",
    )

    ok_c1 = IllustrationDesignBatchItemDTO("c1", "human:woman:adult", (
        IllustrationVisualPartDTO(("hair",), "Dark braided hair", "source_fact", ("c1_f1",), None),
        IllustrationVisualPartDTO(("silhouette",), "Upright posture", "design_assumption", (), "Осанка"),
    ))
    ok_c2 = IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
        IllustrationVisualPartDTO(("face",), "Broad square jaw", "source_fact", ("c2_f1",), None),
        IllustrationVisualPartDTO(("silhouette",), "Heavy shoulders", "design_assumption", (), "Плечи"),
    ))

    # 1. Valid batch succeeds and reverse-maps c1_f1 / c2_f1 to canonical fact_ids.
    good = ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, ok_c2)))
    assert good.ok and good.payload is not None and good.payload["schema_version"] == 3
    assert list(good.payload["cards"][0]["card"]["parts"][1]["fact_ids"]) == ["extract:p0000::f1"]
    assert list(good.payload["cards"][1]["card"]["parts"][1]["fact_ids"]) == ["extract:p0000::f2"]

    # 2. Missing, duplicate, unknown card_id, wrong form_key.
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1,))).ok
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, ok_c1))).ok
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, ok_c2, replace(ok_c1, card_id="c3")))).ok
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, replace(ok_c2, form_key="human:woman:adult")))).ok

    # 3. Cross-card fact_id reference (c2 referencing c1_f1) rejected.
    cross_fact = IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
        IllustrationVisualPartDTO(("face",), "Broad square jaw", "source_fact", ("c1_f1",), None),
    ))
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, cross_fact))).ok

    # 4. Cross-card forbidden_names leak: c1's name ("Clara") inside c2's description_en OR assumption_ru rejected!
    leak_desc = IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
        IllustrationVisualPartDTO(("face",), "Broad square jaw", "source_fact", ("c2_f1",), None),
        IllustrationVisualPartDTO(("silhouette",), "Standing taller than Clara", "design_assumption", (), "Силуэт"),
    ))
    leak_assump = IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
        IllustrationVisualPartDTO(("face",), "Broad square jaw", "source_fact", ("c2_f1",), None),
        IllustrationVisualPartDTO(("silhouette",), "Heavy shoulders", "design_assumption", (), "Рядом с Clara"),
    ))
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, leak_desc))).ok
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, leak_assump))).ok

    # 5. Clothing design_assumption in upper/lower/footwear inside batch card rejected!
    bad_cloth = IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
        IllustrationVisualPartDTO(("face",), "Broad square jaw", "source_fact", ("c2_f1",), None),
        IllustrationVisualPartDTO(("upper",), "Ragged wool coat", "design_assumption", (), "Пальто"),
    ))
    assert not ref._validate_design_batch(batch_spec.summary, IllustrationDesignBatchV2Response((ok_c1, bad_cloth))).ok


async def test_mr3_design_batch_split_to_singleton_without_seal_deadlock(tmp_path: Path) -> None:
    """MR 3: failing 4-card batch splits 4 -> 2+2 -> 1+1 leaves (v2), seals registry with zero deadlock and standard RegistryItems."""
    from linguary.application.ports.llm import LLMResponseFormatError

    design_events: list[tuple[int, int]] = []  # (contract_version, card_count)
    sections = [
        (f"sec-{i}", f"Ch {i}", [(f"b-{i}", f"Hero{i}, a tall adult, paused. Hero{i} nodded.")])
        for i in range(1, 5)
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            u, = data["units"]
            b, = u["blocks"]
            idx = int(b["block_id"].split("-")[1])
            nm = f"Hero{idx}"
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", nm, "person", None, _evidence(b, nm), IllustrationFormEvidenceDTO("human", f"role{idx}", "adult", _evidence(b, "a tall adult"))),
                    IllustrationMentionV2DTO("m2", nm, "person", None, _evidence(b, nm, 2), None),
                ),
                facts=(), covered_source_unit_ids=(u["source_unit_id"],), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        if "cards" in data:
            cards = data["cards"]
            design_events.append((req.contract_version, len(cards)))
            # 4-card batch truncates -> triggers immediate SPLIT into two 2-card batches!
            if len(cards) == 4:
                raise LLMResponseFormatError("truncated batch", truncated=True)
            # First 2-card half (contains role1) returns invalid clothing assumption -> exhausts repairs -> SPLITS to 1+1 singletons!
            if any(c["form_class_en"] == "role1" for c in cards):
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], (
                        IllustrationVisualPartDTO(("upper",), "Invented cloak", "design_assumption", (), "Плащ"),
                    ))
                    for c in cards
                ))
            # Second 2-card half succeeds directly as contract_version=3!
            return IllustrationDesignBatchV2Response(tuple(
                IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], (
                    IllustrationVisualPartDTO(("silhouette",), f"Build for {c['form_class_en']}", "design_assumption", (), "Силуэт"),
                ))
                for c in cards
            ))
        design_events.append((req.contract_version, 1))
        return IllustrationDesignV2Response(data["form_key"], (
            IllustrationVisualPartDTO(("silhouette",), f"Single build for {data['form_class_en']}", "design_assumption", (), "Силуэт"),
        ))

    harness = _seed_book_with_narrative(
        tmp_path, sections_blocks=sections, handler=_handler,
        policy=IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=3),
        book_id="book-mr3-split",
    )
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert (3, 4) in design_events
    assert (3, 2) in design_events
    assert design_events.count((2, 1)) == 2

    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        assert gen is not None and gen.registry_sha256 is not None and gen.calls_reserved == 0
        all_design = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.DESIGN)
        assert sum(1 for s in all_design if s.state is IllustrationScopeState.SPLIT) == 2
        leaves = [s for s in all_design if s.state is not IllustrationScopeState.SPLIT]
        assert len(leaves) == 3 and all(s.state is IllustrationScopeState.ACCEPTED for s in leaves)
        cards, total = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.DESIGN)
        assert total == 4 and len(cards) == 4
        assert all(c.raw_payload()["schema_version"] == 2 and c.item_key.startswith("card:") for c in cards)

    # Also verify splitting a 3-card batch produces 1 single scope (contract_version=2) + 1 two-card batch (contract_version=3).
    from dataclasses import replace as dc_replace
    from linguary.application.illustration_reference import _build_design_batch_scope_spec
    from linguary.domain.book_conditions import thaw

    with harness.uow.read_transaction() as tx:
        rev = tx.illustrations.get_head(harness.book_id).settings_revision
        assert rev is not None
        parent_b = next(s for s in tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.DESIGN) if s.scope_key == "design:b0000")
        three_entries = list(parent_b.summary["cards"][:3])
        batch3_spec = _build_design_batch_scope_spec(scope_key="design:b3", entries=three_entries, depth=0, revision=rev, route_id="test-route")
        batch3_scope = dc_replace(parent_b, scope_key=batch3_spec.scope_key, summary=batch3_spec.summary, input_sha256=batch3_spec.input_sha256)
        split3 = ref._split_children_for_scope(batch3_scope, rev, 0)
        assert split3 is not None and len(split3) == 2
        assert split3[0].summary["is_composite"] is False and "cards" not in split3[0].summary["request_input"]
        assert split3[0].scope_key == three_entries[0]["card_key"]
        assert split3[1].summary["is_composite"] is True and len(split3[1].summary["request_input"]["cards"]) == 2
        assert [c["card_id"] for c in split3[1].summary["request_input"]["cards"]] == ["c1", "c2"]
        assert thaw(split3[1].summary["cards"][0])["card_key"] == three_entries[1]["card_key"]


async def test_mr3_design_batch_per_card_cache_reuse_full_partial_and_legacy_single_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR 3: warm full cache (0 LLM calls), partial cache (3 cached -> immediate RegistryItem + 1 single v2), and legacy single v2 retry."""
    from linguary.adapters.db.illustration_models import IllustrationScopeRow
    from linguary.application import illustration_reference
    from linguary.application.illustrations import revoke_active_in_transaction
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    design_calls: list[tuple[int, int]] = []
    sections = [
        (f"sec-{i}", f"Ch {i}", [(f"b-{i}", f"Persona{i}, a steady adult, walked. Persona{i} smiled.")])
        for i in range(1, 5)
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            u, = data["units"]
            b, = u["blocks"]
            idx = int(b["block_id"].split("-")[1])
            nm = f"Persona{idx}"
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", nm, "person", None, _evidence(b, nm), IllustrationFormEvidenceDTO("human", f"kind{idx}", "adult", _evidence(b, "a steady adult"))),
                    IllustrationMentionV2DTO("m2", nm, "person", None, _evidence(b, nm, 2), None),
                ),
                facts=(), covered_source_unit_ids=(u["source_unit_id"],), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return _same_entity_aliases(data)
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN
        if "cards" in data:
            design_calls.append((req.contract_version, len(data["cards"])))
            return IllustrationDesignBatchV2Response(tuple(
                IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], (
                    IllustrationVisualPartDTO(("silhouette",), f"Steady build {c['form_class_en']}.", "design_assumption", (), "Силуэт"),
                    IllustrationVisualPartDTO(("hair",), "Neat hair", "design_assumption", (), "Волосы"),
                ))
                for c in data["cards"]
            ))
        design_calls.append((req.contract_version, 1))
        return IllustrationDesignV2Response(data["form_key"], (
            IllustrationVisualPartDTO(("silhouette",), f"Steady build {data['form_class_en']}.", "design_assumption", (), "Силуэт"),
            IllustrationVisualPartDTO(("hair",), "Neat hair", "design_assumption", (), "Волосы"),
        ))

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    harness = _seed_book_with_narrative(cache_dir, sections_blocks=sections, handler=_handler, book_id="book-mr3-cache")
    with harness.uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-p4", book_id=harness.book_id, type=ConceptType.PERSON, canonical_source_text="Persona4",
            status=TermStatus.APPROVED, variants=(TermVariant("c-p4", "ru", "Персона4", status=TermStatus.APPROVED),),
        ))
    ref, gen1_id = _create_and_plan(harness)
    with monkeypatch.context() as legacy:
        # Seed SQLite using the previous formatting and normal registry sealing.
        legacy.setattr(illustration_reference, "compose_visual_anchor_en", lambda parts: ", ".join(parts) + ".")
        await _drain_ref_tasks(harness, ref)
    assert design_calls == [(3, 4)]

    with harness.uow.read_transaction() as tx:
        gen1 = tx.illustrations.get_generation(harness.book_id, gen1_id)
        assert gen1 is not None and gen1.registry_sha256 is not None
        gen1_reg_sha = gen1.registry_sha256
        gen1_batch_scope = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.DESIGN)[0]
        cards1, _ = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.DESIGN)
        legacy_cards = {card.item_key: (card.payload_sha256, card.raw_payload()) for card in cards1}
        assert len(legacy_cards) == 4
        assert all("., Neat hair." in payload["visual_anchor_en"] for _, payload in legacy_cards.values())

    def _start_next_gen(req_key: str) -> str:
        with harness.uow.transaction() as tx:
            head = tx.illustrations.get_head(harness.book_id)
            snap = harness.source.snapshot(tx, harness.book_id)
            assert head.settings_id and snap.source_sha256 and snap.manifest and snap.manifest_sha256
            revoke_active_in_transaction(tx, harness.book_id, reason_code="force_new")
            gen, _ = tx.illustrations.create_or_get_generation(
                harness.book_id, settings_id=head.settings_id, request_key=req_key,
                source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
                requested_sections=snap.content_section_ids,
            )
            gen = tx.illustrations.seal_manifest(harness.book_id, gen.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
            ref.plan_scopes(tx, gen, snap)
            return gen.id

    # 1. Warm Gen 2 (all 4 cards cached in Gen 1's batch scope) -> 0 new DESIGN calls and identical registry_sha256!
    gen2_id = _start_next_gen("req-warm-full")
    await _drain_ref_tasks(harness, ref)
    assert design_calls == [(3, 4)]
    with harness.uow.read_transaction() as tx:
        gen2 = tx.illustrations.get_generation(harness.book_id, gen2_id)
        assert gen2 is not None and gen2.registry_sha256 == gen1_reg_sha
        g2_scopes = tx.illustrations.list_scopes(gen2_id, stage=IllustrationScopeStage.DESIGN)
        assert len(g2_scopes) == 4 and all(s.summary.get("reused_from_scope_id") == gen1_batch_scope.id for s in g2_scopes)
        cards2, _ = tx.illustrations.query_registry_items(gen2_id, kind=IllustrationRegistryKind.DESIGN)
        assert {card.item_key: (card.payload_sha256, card.raw_payload()) for card in cards2} == legacy_cards

    # 2. Partial cache (3 cached + 1 invalidated via changed glossary forbidden_names) -> 3 immediately persisted as RegistryItem, 1 sent as single v2!
    with harness.uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-p4", book_id=harness.book_id, type=ConceptType.PERSON, canonical_source_text="Persona4",
            status=TermStatus.APPROVED, variants=(TermVariant("c-p4", "ru", "ПерсонаЧетыре", status=TermStatus.APPROVED),),
        ))
    gen3_id = _start_next_gen("req-warm-partial")
    # Before running the single pending DESIGN task, 3 reused cards are ALREADY persisted in RegistryItem!
    with harness.uow.read_transaction() as tx:
        pre_cards, pre_total = tx.illustrations.query_registry_items(gen3_id, kind=IllustrationRegistryKind.DESIGN)
        assert pre_total == 3 and len(pre_cards) == 3
        g3_pending = tx.illustrations.list_scopes(gen3_id, stage=IllustrationScopeStage.DESIGN, state=IllustrationScopeState.PENDING)
        assert len(g3_pending) == 1 and g3_pending[0].scope_key.startswith("card:")
    await _drain_ref_tasks(harness, ref)
    assert design_calls == [(3, 4), (2, 1)]
    with harness.uow.read_transaction() as tx:
        gen3 = tx.illustrations.get_generation(harness.book_id, gen3_id)
        assert gen3 is not None and gen3.registry_sha256 is not None
        cards3, total3 = tx.illustrations.query_registry_items(gen3_id, kind=IllustrationRegistryKind.DESIGN)
        assert total3 == 4 and len(cards3) == 4
        fresh, = [card for card in cards3 if card.payload_sha256 != legacy_cards[card.item_key][0]]
        anchor = fresh.raw_payload()["visual_anchor_en"]
        assert anchor.endswith(", Neat hair.") and ".," not in anchor

    # 3. Legacy single contract_version=2 DESIGN scope (failed) retries cleanly without SQLite migration!
    with harness.uow.transaction() as tx:
        single_scope = next(
            s for s in tx.illustrations.list_scopes(gen3_id, stage=IllustrationScopeStage.DESIGN)
            if "reused_from_scope_id" not in s.summary
        )
        row = tx.illustrations._session.get(IllustrationScopeRow, single_scope.id)
        assert row is not None
        row.state = IllustrationScopeState.FAILED.value
        row.reason_code = IllustrationReasonCode.PROVIDER_ERROR.value
        row.payload_json = None
        row.output_sha256 = None
        # Mutate input_sha256 so retry executes live LLM call (contract_version=2) instead of reusing itself.
        row.input_sha256 = "9" * 64
        gen3_row = tx.illustrations.get_generation(harness.book_id, gen3_id)
        assert gen3_row is not None
        tx.illustrations.update_generation_state(harness.book_id, gen3_id, state=IllustrationGenerationState.FAILED, reason_code=IllustrationReasonCode.PROVIDER_ERROR.value)
        from linguary.adapters.db.illustration_models import IllustrationGenerationRow
        g3_db = tx.illustrations._session.get(IllustrationGenerationRow, gen3_id)
        assert g3_db is not None
        g3_db.registry_sha256 = None
        tx.illustrations._session.flush()
    svc = IllustrationService(harness.uow, provider_ready_fn=lambda: True, source_snapshot_fn=harness.source.snapshot)
    await svc.retry(harness.book_id, expected_revision=1, expected_generation_id=gen3_id)
    await _drain_ref_tasks(harness, ref)
    assert design_calls == [(3, 4), (2, 1), (2, 1)]
    with harness.uow.read_transaction() as tx:
        gen3_after = tx.illustrations.get_generation(harness.book_id, gen3_id)
        assert gen3_after is not None and gen3_after.registry_sha256 is not None
        reloaded = tx.illustrations.get_scope(single_scope.id)
        assert reloaded is not None and reloaded.state is IllustrationScopeState.ACCEPTED


async def test_mr3_design_batch_verbatim_source_fact_survives_appearance_surname_collision(tmp_path: Path) -> None:
    """MR 3 regression: verbatim source_fact ('Long beard', 'Black hair') passes in 1 batch call alongside 'Mr. Long' / 'Black' without SPLIT, while leaks in design_assumption, assumption_ru, or monochrome rewrite still fail."""
    from linguary.application.illustration_reference import _build_design_batch_scope_spec, _build_design_scope_spec
    from linguary.domain.book_conditions import thaw

    # 1. Pipeline E2E (1 batch DESIGN call, 0 SPLITs): Mr. Long + Sirius Black (alias "Black") + Elder with verbatim "Long beard" & "Black hair".
    design_calls = 0
    sections = [
        ("sec-1", "Ch 1", [("b-1", "Mr. Long, a stout man, entered. Mr. Long sat.")]),
        ("sec-2", "Ch 2", [("b-2", "Sirius Black, a lean man, watched. Black nodded.")]),
        ("sec-3", "Ch 3", [("b-3", "Alden, a tall man with a long beard and black hair, paused. Alden spoke.")]),
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal design_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            u, = data["units"]
            b, = u["blocks"]
            bid = b["block_id"]
            if bid == "b-1":
                return IllustrationExtractV2Response(
                    mentions=(
                        IllustrationMentionV2DTO("m1", "Mr. Long", "person", None, _evidence(b, "Mr. Long"),
                                                 IllustrationFormEvidenceDTO("human", "man", "adult", _evidence(b, "a stout man"))),
                        IllustrationMentionV2DTO("m2", "Mr. Long", "person", None, _evidence(b, "Mr. Long", 2), None),
                    ),
                    facts=(), covered_source_unit_ids=(u["source_unit_id"],), complete=True,
                )
            if bid == "b-2":
                return IllustrationExtractV2Response(
                    mentions=(
                        IllustrationMentionV2DTO("m1", "Sirius Black", "person", None, _evidence(b, "Sirius Black"),
                                                 IllustrationFormEvidenceDTO("human", "man", "adult", _evidence(b, "a lean man"))),
                        IllustrationMentionV2DTO("m2", "Black", "person", "Sirius Black", _evidence(b, "Black", 2), None),
                    ),
                    facts=(), covered_source_unit_ids=(u["source_unit_id"],), complete=True,
                )
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO("m1", "Alden", "person", None, _evidence(b, "Alden"),
                                             IllustrationFormEvidenceDTO("human", "man", "adult", _evidence(b, "a tall man with a long beard and black hair"))),
                    IllustrationMentionV2DTO("m2", "Alden", "person", None, _evidence(b, "Alden", 2), None),
                ),
                facts=(
                    IllustrationFactV2DTO("f-beard", "m1", "permanent", "Длинная борода", "Long beard", ("face",), "set", _evidence(b, "long beard")),
                    IllustrationFactV2DTO("f-hair", "m1", "permanent", "Чёрные волосы", "Black hair", ("hair",), "set", _evidence(b, "black hair")),
                ),
                covered_source_unit_ids=(u["source_unit_id"],), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(decisions=tuple(
                IllustrationAliasDecisionDTO(
                    p["pair_id"],
                    "same_entity" if (p["left"]["name"] == p["right"]["name"] or {p["left"]["name"], p["right"]["name"]} == {"Sirius Black", "Black"}) else "different",
                    (),
                )
                for p in data["pairs"]
            ))
        assert req.kind is LLMResponseKind.ILLUSTRATION_DESIGN and req.contract_version == 3
        design_calls += 1
        items = []
        for card in data["cards"]:
            parts = [
                IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None)
                for f in card["facts"]
            ]
            parts.append(IllustrationVisualPartDTO(("silhouette",), "Upright adult posture", "design_assumption", (), "Осанка"))
            items.append(IllustrationDesignBatchItemDTO(card["card_id"], card["form_key"], tuple(parts)))
        return IllustrationDesignBatchV2Response(tuple(items))

    harness = _seed_book_with_narrative(tmp_path, sections_blocks=sections, handler=_handler, book_id="book-mr3-surname-fact")
    ref, gen_id = _create_and_plan(harness)
    await _drain_ref_tasks(harness, ref)

    assert design_calls == 1
    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, gen_id)
        assert gen is not None and gen.registry_sha256 is not None
        d_scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.DESIGN)
        assert len(d_scopes) == 1 and d_scopes[0].state is IllustrationScopeState.ACCEPTED
        cards, total = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.DESIGN)
        assert total == 3
        assert any("Long beard" in c.raw_payload()["visual_anchor_en"] and "Black hair" in c.raw_payload()["visual_anchor_en"] for c in cards)

    # 2. Direct validator checks: leaks in design_assumption, assumption_ru, OR monochrome rewrite of source_fact MUST still be rejected!
    with harness.uow.read_transaction() as tx:
        rev = tx.illustrations.get_head(harness.book_id).settings_revision
        assert rev is not None
    ent_long = {"entity_id": "ent-long", "entity_kind": "person", "canonical_name": "Mr. Long", "aliases": []}
    ent_alden = {"entity_id": "ent-alden", "entity_kind": "person", "canonical_name": "Alden", "aliases": []}
    req_long = {"form_key": "human:man:adult", "family": "human", "form_class_en": "man", "age_band": "adult", "style": "monochrome_ink", "facts": []}
    req_alden = {"form_key": "human:man:adult", "family": "human", "form_class_en": "man", "age_band": "adult", "style": "monochrome_ink",
                 "facts": [{"fact_id": "f1", "slots": ["upper"], "operation": "set", "description_en": "Emerald green cloak"}]}
    s1 = _build_design_scope_spec(entity=ent_long, request_input=req_long, revision=rev, route_id="r", design_cutoff="000000:000000:00000001", fact_aliases={})
    s2 = _build_design_scope_spec(entity=ent_alden, request_input=req_alden, revision=rev, route_id="r", design_cutoff="000000:000000:00000002", fact_aliases={"f1": "extract:p0000::f1"})
    batch = _build_design_batch_scope_spec(
        scope_key="design:b0000",
        entries=[{**thaw(s.summary), "card_key": s.scope_key, "card_input_sha256": s.input_sha256} for s in (s1, s2)],
        depth=0, revision=rev, route_id="r",
    )
    ok_c1 = IllustrationDesignBatchItemDTO("c1", "human:man:adult", (
        IllustrationVisualPartDTO(("silhouette",), "Stout frame", "design_assumption", (), "Силуэт"),
    ))
    # Monochrome rewrite leaking "Long" (description != original) -> rejected!
    rewrite_leak = IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
        IllustrationVisualPartDTO(("upper",), "Long dark cloak", "source_fact", ("c2_f1",), None),
    ))
    assert not ref._validate_design_batch(batch.summary, IllustrationDesignBatchV2Response((ok_c1, rewrite_leak))).ok
    # Clean monochrome rewrite passes; adding design_assumption or assumption_ru with "Long" -> rejected!
    clean_rewrite = IllustrationVisualPartDTO(("upper",), "Dark woven cloak", "source_fact", ("c2_f1",), None)
    assert ref._validate_design_batch(batch.summary, IllustrationDesignBatchV2Response((
        ok_c1, IllustrationDesignBatchItemDTO("c2", "human:man:adult", (clean_rewrite,)),
    ))).ok
    assert not ref._validate_design_batch(batch.summary, IllustrationDesignBatchV2Response((
        ok_c1, IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
            clean_rewrite, IllustrationVisualPartDTO(("hair",), "Long wavy hair", "design_assumption", (), "Волосы"),
        )),
    ))).ok
    assert not ref._validate_design_batch(batch.summary, IllustrationDesignBatchV2Response((
        ok_c1, IllustrationDesignBatchItemDTO("c2", "human:man:adult", (
            clean_rewrite, IllustrationVisualPartDTO(("hair",), "Wavy hair", "design_assumption", (), "Как у Mr Long"),
        )),
    ))).ok


def test_mri1_time_jumps_skip_headings_and_timeline_skips_non_jump_none_family(tmp_path: Path) -> None:
    """MR I1: _find_confirmed_time_jumps skips BlockType.HEADING (both opening blocks and scene starts
    within the same scene), _canonicalize_form_timeline emits delta_years and skips non-jump family=None
    after/at valid forms while preserving all-None entities, and _validate_extract normalizes only exact
    human form labels (leaving 'giant spider'/'giant squid' nonhuman)."""
    from linguary.application.illustration_reference import (
        _canonicalize_form_timeline,
        _find_confirmed_time_jumps,
    )
    from linguary.application.illustration_source import IllustrationSourceSnapshot, SectionManifestEntry
    from linguary.domain.content_plan import Scene
    from linguary.domain.illustration_appearance import (
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        build_form_key,
    )
    from linguary.domain.illustrations import IllustrationScope

    def _blk(sec_id: str, bid: str, order: int, text: str, btype: BlockType = BlockType.PARAGRAPH) -> DocumentBlock:
        return DocumentBlock(
            id=bid, section_id=sec_id, type=btype, order=order, text=text,
            source_reference=SourceReference(f"Text/{sec_id}.xhtml", f"p[{order}]"),
            support_status=SupportStatus.SUPPORTED,
        )

    sec0 = DocumentSection(
        id="sec-0", document_id="doc-mri1", title="Ch 1", order=0, source_resource_path="Text/sec-0.xhtml",
        blocks=(
            _blk("sec-0", "h0", 0, "CHAPTER ONE", BlockType.HEADING),
            _blk("sec-0", "p0", 1, "A year later, the lantern still burned outside."),
        ),
    )
    sec1 = DocumentSection(
        id="sec-1", document_id="doc-mri1", title="Ch 2", order=1, source_resource_path="Text/sec-1.xhtml",
        blocks=(
            _blk("sec-1", "h1", 0, "CHAPTER TWO", BlockType.HEADING),
            _blk("sec-1", "h2", 1, "THE GLASS ROOM", BlockType.HEADING),
            _blk("sec-1", "p1", 2, "Nearly ten years had passed since the boy arrived on the doorstep."),
            _blk("sec-1", "p2", 3, "Ordinary breakfast continued in the kitchen."),
            _blk("sec-1", "p3", 4, "Ten years later, nothing inside the drawer had moved."),
            _blk("sec-1", "h3", 5, "PART TWO", BlockType.HEADING),
            _blk("sec-1", "p4", 6, "Five years later, the carriage rolled down the lane."),
            _blk("sec-1", "h4", 7, "EPILOGUE", BlockType.HEADING),
            _blk("sec-1", "p5", 8, "Six years later, the old clock stopped."),
        ),
    )
    doc = CanonicalDocument(
        id="doc-mri1", metadata=BookMetadata(title="Heading Jumps"),
        source_language="en", target_language="ru", sections=(sec0, sec1),
    )
    snap = IllustrationSourceSnapshot(
        book_id="doc-mri1", compatible=True, ready=True, reason_code=None,
        source_sha256="a" * 64, conditions_id="c1", conditions_revision=1,
        expected_chapters=2, ready_chapters=2, skipped_sections=0, blocking_section_id=None,
        content_section_ids=("sec-0", "sec-1"), manifest={}, manifest_sha256="b" * 64,
        source_authority={},
        entries=(
            SectionManifestEntry(
                section_id="sec-0", order=0, title="Ch 1", skipped=False, skip_reason=None, block_digests={},
                scenes=(Scene(id="s0", order=0, start_block_id="h0", end_block_id="p0", summary="Intro"),),
            ),
            SectionManifestEntry(
                section_id="sec-1", order=1, title="Ch 2", skipped=False, skip_reason=None, block_digests={},
                scenes=(
                    Scene(id="s1", order=0, start_block_id="h1", end_block_id="p3", summary="Morning"),
                    # Scene starts on Heading h3 -> shifts to p4 (same scene)!
                    Scene(id="s2", order=1, start_block_id="h3", end_block_id="p4", summary="Part two"),
                    # Heading-only scene h4 MUST NOT leak into next block p5!
                    Scene(id="s3", order=2, start_block_id="h4", end_block_id="h4", summary="Divider"),
                ),
            ),
        ),
    )
    jumps = _find_confirmed_time_jumps(doc, snap)
    # sec-0 "A year later" rejected; sec-1 textual[2] (after 2 Headings) and scene s2 p4 (after h3) found;
    # mid-chapter p3 and post-divider p5 (outside heading-only scene s3) excluded.
    assert [(sec, blk, yrs) for sec, blk, _ch, yrs in jumps] == [(1, 2, 10), (1, 6, 5)]

    # 2. _canonicalize_form_timeline records delta_years on injected jumps, skips non-jump family=None
    #    once a valid form is established (or at the same position), and keeps all-None entities intact.
    fk_infant = build_form_key("human", "baby", "infant")
    fk_adult = build_form_key("human", "man", "adult")
    fk_giant = build_form_key(None, "giant", None)
    fk_goblin = build_form_key(None, "goblin", None)

    jumped_forms, _, _, _, _ = _canonicalize_form_timeline(
        [
            ("m0", {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000001:00000000"}),
            ("m1", {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "person", "age_band": None, "known_at_position_key": "000001:000003:00000000"}),
        ],
        time_jumps=jumps,
    )
    jump_entries = [f for f in jumped_forms if f["form_key"] == TIME_JUMP_FORM_KEY]
    assert len(jump_entries) == 1
    assert jump_entries[0]["known_at_position_key"] == "000001:000002:00000007"
    assert jump_entries[0]["delta_years"] == 10

    hagrid_forms, hagrid_mkeys, hagrid_pos_keys, hagrid_cards, _ = _canonicalize_form_timeline([
        ("m-a", {"form_key": fk_giant, "family": None, "form_class_en": "giant", "age_band": None, "known_at_position_key": "000000:000001:00000010"}),
        ("m-b", {"form_key": fk_adult, "family": "human", "form_class_en": "man", "age_band": "adult", "known_at_position_key": "000000:000001:00000010"}),
        ("m-c", {"form_key": fk_giant, "family": None, "form_class_en": "giant", "age_band": None, "known_at_position_key": "000010:000003:00000000"}),
    ])
    assert len(hagrid_forms) == 1 and hagrid_forms[0]["family"] == "human" and hagrid_forms[0]["form_key"] == fk_adult
    assert hagrid_mkeys == {"m-a": None, "m-b": fk_adult, "m-c": None}
    assert "000010:000003:00000000" not in hagrid_pos_keys
    assert list(hagrid_cards) == [fk_adult]

    goblin_forms, goblin_mkeys, _, goblin_cards, _ = _canonicalize_form_timeline([
        ("g1", {"form_key": fk_goblin, "family": None, "form_class_en": "goblin", "age_band": None, "known_at_position_key": "000010:000001:00000000"}),
        ("g2", {"form_key": fk_goblin, "family": None, "form_class_en": "goblin", "age_band": None, "known_at_position_key": "000010:000002:00000000"}),
    ])
    assert len(goblin_forms) == 2 and all(f["family"] is None for f in goblin_forms)
    assert goblin_mkeys == {"g1": None, "g2": None}
    assert goblin_cards == {}

    # 3. _validate_extract normalizes exact human labels from family=None -> 'human',
    #    while keeping 'giant spider'/'giant squid' nonhuman (and not promoting them from None) and 'goblin' None.
    text = (
        "The giant met a boy, girl, man, woman, adult, child, adolescent, elderly, stranger, "
        "a giant spider, a giant squid, a creeping giant spider, and a goblin."
    )
    blk = _blk("sec-0", "b-val", 0, text)
    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Ch 1", [("b-val", text)])],
        handler=lambda _r, _n: None,
        book_id="book-mri1-validate",
    )
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)
    scope = IllustrationScope(
        id="sc-1",
        generation_id="gen-1",
        parent_scope_id=None,
        stage=IllustrationScopeStage.EXTRACT,
        scope_key="extract:p0000",
        section_id="sec-0",
        section_order=0,
        section_title="Ch 1",
        task_id=None,
        input_sha256="c" * 64,
        state=IllustrationScopeState.PENDING,
        reason_code=None,
        attempt_id=None,
        output_sha256=None,
        payload=None,
        summary={"expected_source_unit_ids": ["u0"], "ordered_block_ids": ["b-val"]},
        created_at=datetime(2026, 12, 29, tzinfo=UTC),
        updated_at=datetime(2026, 12, 29, tzinfo=UTC),
    )

    def _ev(excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO("b-val", text, excerpt, occ)

    human_labels = ("giant", "boy", "girl", "man", "woman", "adult", "child", "adolescent", "elderly", "stranger")
    dto = IllustrationExtractV2Response(
        mentions=(
            *(
                IllustrationMentionV2DTO(
                    f"mh-{idx}", lbl, "person", None, _ev(lbl, 1),
                    IllustrationFormEvidenceDTO(None, lbl.title() if idx == 1 else lbl, None, _ev(lbl, 1)),
                )
                for idx, lbl in enumerate(human_labels)
            ),
            IllustrationMentionV2DTO("m-spider-nh", "giant spider", "person", None, _ev("giant spider", 1), IllustrationFormEvidenceDTO("nonhuman", "giant spider", None, _ev("giant spider", 1))),
            IllustrationMentionV2DTO("m-squid-nh", "giant squid", "person", None, _ev("giant squid", 1), IllustrationFormEvidenceDTO("nonhuman", "giant squid", None, _ev("giant squid", 1))),
            IllustrationMentionV2DTO("m-spider-none", "giant spider", "person", None, _ev("giant spider", 2), IllustrationFormEvidenceDTO(None, "giant spider", None, _ev("giant spider", 2))),
            IllustrationMentionV2DTO("m-goblin", "goblin", "person", None, _ev("goblin", 1), IllustrationFormEvidenceDTO(None, "goblin", None, _ev("goblin", 1))),
        ),
        facts=(),
        covered_source_unit_ids=("u0",),
        complete=True,
    )
    res = ref._validate_extract(scope, dto, {"b-val": (0, 0, blk)})
    assert res.ok and res.payload is not None
    by_id = {m["mention_id"]: m["form"] for m in res.payload["mentions"]}
    for idx, lbl in enumerate(human_labels):
        assert by_id[f"mh-{idx}"]["family"] == "human", lbl
        assert by_id[f"mh-{idx}"]["form_key"] == LEGACY_HUMAN_FORM_KEY, lbl
    assert by_id["m-spider-nh"]["family"] == "nonhuman"
    assert by_id["m-squid-nh"]["family"] == "nonhuman"
    assert by_id["m-spider-none"]["family"] is None
    assert by_id["m-goblin"]["family"] is None


def test_mri1_duplicate_llm_time_jump_in_same_block_preserves_inferred_age_and_indelible_traits() -> None:
    """MR I1 regression: LLM-emitted TIME_JUMP_FORM_KEY in the same block as a confirmed time jump
    (either after or before j_char) must not erase delta_years / inferred AgeBand / indelible traits,
    while an unconfirmed LLM time jump in a separate block keeps strict refusal."""
    from linguary.application.illustration_reference import _canonicalize_form_timeline
    from linguary.domain.illustration_appearance import (
        CharacterCard,
        FormEvidence,
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        VisualPart,
        build_form_key,
        resolve_character_appearance,
    )

    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "human", "child")

    infant_frame = VisualPart(("silhouette",), "Compact infant frame", "design_assumption", (), "Младенец")
    swaddle = VisualPart(("upper", "lower"), "Wrapped in blankets", "source_fact", ("f-swaddle",), temporal_scope="permanent")
    black_hair = VisualPart(("hair",), "Jet-black hair", "source_fact", ("f-hair",), temporal_scope="permanent")
    scar = VisualPart(("mark",), "Lightning scar on forehead", "source_fact", ("f-scar",), temporal_scope="permanent")
    cloak = VisualPart(("upper",), "Dark wool cloak", "source_fact", ("f-cloak",), temporal_scope="permanent")
    infant_card = CharacterCard(
        FormEvidence(fk_infant, "human", "infant", "000000:000001:00000010", form_class_en="baby"),
        (infant_frame,),
    )
    facts = [
        ("000000:000001:00000010", fk_infant, swaddle),
        ("000000:000001:00000012", fk_infant, black_hair),
        ("000000:000001:00000014", fk_infant, scar),
        ("000001:000002:00000050", None, cloak),
    ]
    confirmed_jumps = ((1, 2, 7, 10),)

    def _to_domain_forms(raw_forms: list[dict[str, Any]]) -> list[FormEvidence]:
        return [
            FormEvidence(
                f["form_key"],
                f["family"],
                f["age_band"],
                f["known_at_position_key"],
                form_class_en=f.get("form_class_en"),
                delta_years=f.get("delta_years"),
            )
            for f in raw_forms
        ]

    # 1. LLM time jump AFTER j_char (typical: proof end :27 vs m.start() :07) AND BEFORE j_char (:02 vs :07)
    #    in the same block (1, 2): both keep a single delta_years=10 jump, infer child, and transfer indelible traits.
    for llm_pos in ("000001:000002:00000027", "000001:000002:00000002"):
        norm, mkeys, _, cards, _ = _canonicalize_form_timeline(
            [
                ("m0", {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000001:00000010"}),
                ("m-jump", {"form_key": TIME_JUMP_FORM_KEY, "family": None, "form_class_en": "time jump", "age_band": None, "known_at_position_key": llm_pos}),
            ],
            time_jumps=confirmed_jumps,
        )
        jumps_out = [f for f in norm if f["form_key"] == TIME_JUMP_FORM_KEY]
        assert len(jumps_out) == 1, (llm_pos, norm)
        assert jumps_out[0]["delta_years"] == 10, (llm_pos, jumps_out)
        assert mkeys["m-jump"] is None
        assert list(cards) == [fk_infant]

        resolved = resolve_character_appearance(
            _to_domain_forms(norm),
            (infant_card,),
            facts,
            event_position="000001:000002:00000060",
        )
        assert resolved.form_key == fk_child, (llm_pos, resolved)
        assert resolved.form_label == "human, child", (llm_pos, resolved)
        assert resolved.parts == (black_hair, cloak, scar), (llm_pos, resolved)
        assert "Wrapped in blankets" not in resolved.visual_anchor_en
        assert "Compact infant frame" not in resolved.visual_anchor_en

        # Also works when a subsequent human(age_band=None) mention follows in a later block.
        norm_later, _, _, _, _ = _canonicalize_form_timeline(
            [
                ("m0", {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000001:00000010"}),
                ("m-jump", {"form_key": TIME_JUMP_FORM_KEY, "family": None, "form_class_en": "time jump", "age_band": None, "known_at_position_key": llm_pos}),
                ("m2", {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "form_class_en": "boy", "age_band": None, "known_at_position_key": "000001:000003:00000010"}),
            ],
            time_jumps=confirmed_jumps,
        )
        res_later = resolve_character_appearance(
            _to_domain_forms(norm_later),
            (infant_card,),
            facts,
            event_position="000001:000003:00000020",
        )
        assert res_later.form_key == fk_child
        assert res_later.form_label == "human: boy, child"
        assert res_later.parts == (black_hair, cloak, scar)

    # 2. Unconfirmed LLM time jump in another block with NO matching confirmed time_jumps keeps strict refusal.
    unconfirmed_norm, _, _, _, _ = _canonicalize_form_timeline(
        [
            ("m0", {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000001:00000010"}),
            ("m-jump", {"form_key": TIME_JUMP_FORM_KEY, "family": None, "form_class_en": "time jump", "age_band": None, "known_at_position_key": "000002:000005:00000010"}),
        ],
        time_jumps=(),
    )
    assert len([f for f in unconfirmed_norm if f["form_key"] == TIME_JUMP_FORM_KEY]) == 1
    assert unconfirmed_norm[-1].get("delta_years") is None
    strict_res = resolve_character_appearance(
        _to_domain_forms(unconfirmed_norm),
        (infant_card,),
        [("000000:000001:00000010", fk_infant, swaddle), ("000000:000001:00000014", fk_infant, scar)],
        event_position="000002:000005:00000020",
    )
    assert strict_res.form_key is None
    assert strict_res.form_label is None
    assert strict_res.parts == ()

    # 3. Separate LLM time jump in a DIFFERENT block after a confirmed jump in (1, 2) is NOT suppressed.
    separate_norm, _, _, _, _ = _canonicalize_form_timeline(
        [
            ("m0", {"form_key": fk_infant, "family": "human", "form_class_en": "baby", "age_band": "infant", "known_at_position_key": "000000:000001:00000010"}),
            ("m-other-jump", {"form_key": TIME_JUMP_FORM_KEY, "family": None, "form_class_en": "time jump", "age_band": None, "known_at_position_key": "000002:000005:00000010"}),
        ],
        time_jumps=confirmed_jumps,
    )
    separate_jumps = [f for f in separate_norm if f["form_key"] == TIME_JUMP_FORM_KEY]
    assert len(separate_jumps) == 2
    assert separate_jumps[0]["delta_years"] == 10
    assert separate_jumps[1].get("delta_years") is None
    separate_res = resolve_character_appearance(
        _to_domain_forms(separate_norm),
        (infant_card,),
        [("000000:000001:00000014", fk_infant, scar)],
        event_position="000002:000005:00000020",
    )
    assert separate_res.form_key is None
    assert separate_res.parts == ()


def test_mri1_exact_human_giant_normalization_timeline_alias_and_underfootwear_extract(
    tmp_path: Path,
) -> None:
    """MR I1 (audit): exact human labels normalize nonhuman->human across EXTRACT/timeline/card_inputs/ALIAS
    without affecting family=None or giant spider/squid, and EXTRACT coerces state_change underfootwear to episodic."""
    from linguary.application.illustration_reference import (
        _V2_CONTEXT_BLOCK_WINDOW,
        _V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
        _canonicalize_form_timeline,
        _card_inputs,
        _normalize_exact_human_form_family,
    )
    from linguary.domain.illustration_appearance import (
        CharacterCard,
        FormEvidence,
        LEGACY_HUMAN_FORM_KEY,
        VisualPart,
        build_form_key,
        resolve_character_appearance,
    )
    from linguary.domain.illustrations import IllustrationScope

    # 1. Direct _normalize_exact_human_form_family checks.
    for label in ("giant", "the giant", "a giant", "man", "a man", "stranger", "The Giant"):
        assert _normalize_exact_human_form_family("nonhuman", label) == "human", label
        assert _normalize_exact_human_form_family(None, label) == "human", label
    for nonhuman_label in ("giant spider", "giant squid", "a giant spider", "troll", "goblin", "owl", "cat"):
        assert _normalize_exact_human_form_family("nonhuman", nonhuman_label) == "nonhuman", nonhuman_label
        assert _normalize_exact_human_form_family(None, nonhuman_label) is None, nonhuman_label

    # 2. _canonicalize_form_timeline + _card_inputs unify human/man + nonhuman/giant,
    #    recompute raw_key even with preserve_custom_keys=True, and return old_raw_key in 5th set.
    fk_adult = build_form_key("human", "man", "adult")
    fk_nh_giant = build_form_key("nonhuman", "giant", None)
    fk_spider = build_form_key("nonhuman", "giant spider", None)

    norm, mkeys, _, card_forms, remapped = _canonicalize_form_timeline(
        [
            ("m-ch1", {"form_key": fk_adult, "family": "human", "form_class_en": "man", "age_band": "adult", "known_at_position_key": "000000:000001:00000000"}),
            ("m-ch4", {"form_key": fk_nh_giant, "family": "nonhuman", "form_class_en": "giant", "age_band": None, "known_at_position_key": "000003:000001:00000000"}),
        ],
    )
    assert len(card_forms) == 1 and list(card_forms) == [fk_adult]
    assert all(f["family"] == "human" and f["form_key"] == fk_adult for f in norm)
    assert mkeys == {"m-ch1": fk_adult, "m-ch4": fk_adult}
    assert fk_nh_giant in remapped

    # Resolve appearance after Ch.4 giant mention: beard/hair/coat/boots all survive on the single human form!
    domain_forms = [
        FormEvidence(f["form_key"], f["family"], f["age_band"], f["known_at_position_key"], form_class_en=f["form_class_en"])
        for f in norm
    ]
    beard_hair = VisualPart(("hair",), "Long tangled black hair and bushy beard", "source_fact", ("f-hair",), temporal_scope="permanent")
    coat = VisualPart(("upper",), "Huge moleskin overcoat", "source_fact", ("f-coat",), temporal_scope="permanent")
    boots = VisualPart(("footwear",), "Huge leather boots", "source_fact", ("f-boots",), temporal_scope="permanent")
    card = CharacterCard(domain_forms[0], (beard_hair, coat, boots))
    resolved = resolve_character_appearance(
        domain_forms,
        (card,),
        [
            ("000000:000001:00000000", fk_adult, beard_hair),
            ("000000:000001:00000001", fk_adult, coat),
            ("000000:000001:00000002", fk_adult, boots),
        ],
        event_position="000004:000001:00000000",
    )
    assert resolved.form_key == fk_adult
    assert resolved.parts == (beard_hair, coat, boots)

    # _card_inputs with preserve_custom_keys=True recomputes raw_key and retains permanent facts stored under old_raw_key.
    legacy_giant_ent = {
        "canonical_name": "Keeper",
        "aliases": [],
        "forms": [
            {"form_key": "nonhuman:giant", "family": "nonhuman", "form_class_en": "giant", "age_band": "adult", "known_at_position_key": "000000:000001:00000000"},
            {"form_key": fk_adult, "family": "human", "form_class_en": "man", "age_band": "adult", "known_at_position_key": "000001:000001:00000000"},
        ],
    }
    legacy_giant_facts = [
        {"fact_id": "f-beard", "temporal_scope": "permanent", "form_key": "nonhuman:giant", "position_key": "000000:000001:00000000", "slots": ["hair"], "operation": "set", "description_en": "Long bushy black beard"},
        {"fact_id": "f-boots", "temporal_scope": "permanent", "form_key": "nonhuman:giant", "position_key": "000000:000001:00000000", "slots": ["footwear"], "operation": "set", "description_en": "Heavy leather boots"},
    ]
    card_reqs = _card_inputs(legacy_giant_ent, legacy_giant_facts, "ink_watercolor")
    assert len(card_reqs) == 1
    assert card_reqs[0][1]["form_key"] == fk_adult
    assert card_reqs[0][1]["family"] == "human"
    assert sorted(f["description_en"] for f in card_reqs[0][1]["facts"]) == [
        "Heavy leather boots",
        "Long bushy black beard",
    ]

    # Nonhuman compound species stay nonhuman in _canonicalize_form_timeline.
    sp_norm, _, _, sp_cards, _ = _canonicalize_form_timeline([
        ("s1", {"form_key": fk_spider, "family": "nonhuman", "form_class_en": "giant spider", "age_band": None, "known_at_position_key": "000000:000001:00000000"}),
    ])
    assert sp_norm[0]["family"] == "nonhuman" and list(sp_cards) == [fk_spider]

    # 3. ALIAS candidate blocking normalizes nonhuman/giant -> human so giant<->human pairs beyond
    #    _V2_NONHUMAN_TRANSFORM_BLOCK_WINDOW (15) but within _V2_CONTEXT_BLOCK_WINDOW (30) are KEPT,
    #    while giant spider<->human pairs at the same 20-block distance are EXCLUDED.
    alias_mentions = [
        {"mention_key": "m-man", "name": "Keeper", "entity_kind": "person", "position_key": format_position_key(0, 1, 0), "form": {"form_key": fk_adult, "family": "human", "form_class_en": "man"}},
        {"mention_key": "m-giant", "name": "the giant", "entity_kind": "person", "position_key": format_position_key(3, 50, 0), "form": {"form_key": fk_nh_giant, "family": "nonhuman", "form_class_en": "giant"}},
        {"mention_key": "m-man-ch3", "name": "Keeper", "entity_kind": "person", "position_key": format_position_key(3, 70, 0)},
        {"mention_key": "m-spider", "name": "giant spider", "entity_kind": "person", "position_key": format_position_key(5, 50, 0), "form": {"form_key": fk_spider, "family": "nonhuman", "form_class_en": "giant spider"}},
        {"mention_key": "m-man-ch5", "name": "Keeper", "entity_kind": "person", "position_key": format_position_key(5, 70, 0)},
    ]
    alias_pairs = build_alias_candidate_pairs(
        alias_mentions,
        pre_merged_anchors={"m-man": "m-man", "m-man-ch3": "m-man", "m-man-ch5": "m-man"},
        cluster_aware_context=True,
        context_block_window=_V2_CONTEXT_BLOCK_WINDOW,
        context_neighbors_low_signal=_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS,
    )
    assert ("m-giant", "m-man") in alias_pairs
    assert ("m-man", "m-spider") not in alias_pairs

    # 4. _validate_extract: nonhuman giant/the giant -> human, giant spider/squid stay nonhuman;
    #    footwear state_change with socks/barefoot -> episodic, while permanent barefoot & shoes/boots stay intact.
    text = (
        "The giant stood by a giant spider and a giant squid. "
        "Leo pulled on a pair of socks, walked barefoot on the rug, then wore socks and brown shoes and heavy boots. "
        "Maya went barefoot all her life."
    )
    blk = DocumentBlock(
        id="b-mri1",
        section_id="sec-0",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        source_reference=SourceReference("Text/sec-0.xhtml", "p[0]"),
        support_status=SupportStatus.SUPPORTED,
    )
    harness = _seed_book_with_narrative(
        tmp_path,
        sections_blocks=[("sec-0", "Ch 1", [("b-mri1", text)])],
        handler=lambda _r, _n: None,
        book_id="book-mri1-audit-val",
    )
    ref = IllustrationReference(harness.uow, source=harness.source, runtime=harness.runtime)
    scope = IllustrationScope(
        id="sc-mri1",
        generation_id="gen-1",
        parent_scope_id=None,
        stage=IllustrationScopeStage.EXTRACT,
        scope_key="extract:p0000",
        section_id="sec-0",
        section_order=0,
        section_title="Ch 1",
        task_id=None,
        input_sha256="d" * 64,
        state=IllustrationScopeState.PENDING,
        reason_code=None,
        attempt_id=None,
        output_sha256=None,
        payload=None,
        summary={"expected_source_unit_ids": ["u0"], "ordered_block_ids": ["b-mri1"]},
        created_at=datetime(2026, 12, 30, tzinfo=UTC),
        updated_at=datetime(2026, 12, 30, tzinfo=UTC),
    )

    def _ev(excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO("b-mri1", text, excerpt, occ)

    dto = IllustrationExtractV2Response(
        mentions=(
            IllustrationMentionV2DTO("m-giant", "The giant", "person", None, _ev("The giant"), IllustrationFormEvidenceDTO("nonhuman", "the giant", None, _ev("The giant"))),
            IllustrationMentionV2DTO("m-spider", "giant spider", "person", None, _ev("giant spider"), IllustrationFormEvidenceDTO("nonhuman", "giant spider", None, _ev("giant spider"))),
            IllustrationMentionV2DTO("m-squid", "giant squid", "person", None, _ev("giant squid"), IllustrationFormEvidenceDTO("nonhuman", "giant squid", None, _ev("giant squid"))),
            IllustrationMentionV2DTO("m-leo", "Leo", "person", None, _ev("Leo"), IllustrationFormEvidenceDTO("human", "boy", "child", _ev("Leo"))),
            IllustrationMentionV2DTO("m-maya", "Maya", "person", None, _ev("Maya"), IllustrationFormEvidenceDTO("human", "girl", "child", _ev("Maya"))),
        ),
        facts=(
            IllustrationFactV2DTO("f-socks", "m-leo", "state_change", "Надевает носки", "Puts on a pair of socks.", ("footwear",), "set", _ev("a pair of socks")),
            IllustrationFactV2DTO("f-bare-sc", "m-leo", "state_change", "Босиком", "Barefoot on the rug", ("footwear",), "set", _ev("walked barefoot")),
            IllustrationFactV2DTO("f-socks-shoes", "m-leo", "state_change", "Носки и ботинки", "Socks and brown shoes", ("footwear",), "set", _ev("socks and brown shoes")),
            IllustrationFactV2DTO("f-boots", "m-leo", "state_change", "Тяжёлые сапоги", "Heavy boots", ("footwear",), "set", _ev("heavy boots")),
            IllustrationFactV2DTO("f-bare-perm", "m-maya", "permanent", "Всегда босиком", "Barefoot", ("footwear",), "set", _ev("went barefoot")),
        ),
        covered_source_unit_ids=("u0",),
        complete=True,
    )
    res = ref._validate_extract(scope, dto, {"b-mri1": (0, 0, blk)})
    assert res.ok and res.payload is not None
    mentions_by_id = {m["mention_id"]: m["form"] for m in res.payload["mentions"]}
    assert mentions_by_id["m-giant"]["family"] == "human"
    assert mentions_by_id["m-giant"]["form_key"] == LEGACY_HUMAN_FORM_KEY
    assert mentions_by_id["m-spider"]["family"] == "nonhuman"
    assert mentions_by_id["m-squid"]["family"] == "nonhuman"

    facts_by_id = {f["local_fact_id"]: f for f in res.payload["facts"]}
    assert facts_by_id["f-socks"]["temporal_scope"] == "episodic"
    assert facts_by_id["f-bare-sc"]["temporal_scope"] == "episodic"
    assert facts_by_id["f-socks-shoes"]["temporal_scope"] == "state_change"
    assert facts_by_id["f-boots"]["temporal_scope"] == "state_change"
    assert facts_by_id["f-bare-perm"]["temporal_scope"] == "permanent"
    assert facts_by_id["f-socks"]["extract_rules_version"] == 5










