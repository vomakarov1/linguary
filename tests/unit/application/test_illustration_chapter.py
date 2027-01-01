"""Unit and persistence tests for chapter fact scoping, prompt rendering, and acceptance (`P3.T2`)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from linguary.adapters.config import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    ReadingSettings,
    StorageSettings,
)
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm.payloads import parse_payload
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.analysis_pass_cache import (
    decode_illustration_pass,
    decode_pass,
    encode_illustration_pass,
    encode_pass,
)
from linguary.application.context_builder import ContextBuilder
from linguary.application.illustration_chapter import (
    IllustrationChapter,
    resolve_moments_with_shortlist_fallback,
)
from linguary.application.illustration_dto import (
    IllustrationCandidateEventV2DTO,
    IllustrationCandidatesV2Response,
    IllustrationPromptResponse,
    IllustrationPromptV2Response,
    IllustrationSelectionReasonDTO,
    IllustrationSelectionResponse,
    TextEvidenceDTO,
)
from linguary.application.illustration_selection import (
    SelectedAnchor,
    SelectedMomentCard,
    SelectedMoments,
)
from linguary.application.illustration_source import (
    IllustrationSource,
    SectionManifestEntry,
    _pass_model_dependencies,
    compute_chapter_fingerprint,
)
from linguary.application.illustration_validation import (
    MONOCHROME_INK_DIRECTIVE,
    ChapterIllustrationPlan,
    IllustrationAppearance,
    ValidatedMoment,
    compose_monochrome_prompt,
    resolve_insert_after_block_id,
    validate_moment,
)
from linguary.application.llm_dto import (
    NarrativeAnalysisResponse,
    QuotedSceneResponse,
)
from linguary.application.ports.llm import LLMClient, LLMRequest, LLMResponse, LLMResponseKind
from linguary.application.ports.persistence import BookRecord
from linguary.application.token_budget import narrative_max_fragment_blocks_for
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
    SourceReference,
    SupportStatus,
    TaskStatus,
    TaskType,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import SourceAnchor, canonical_sha
from linguary.domain.illustration_appearance import VISUAL_SLOT_ORDER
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
    RegistryItem,
    format_position_key,
)
from linguary.domain.llm_log import LLMCallStage
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy


class _ScriptedClient(LLMClient):
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.requests: list[LLMRequest[Any]] = []

    async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
        self.requests.append(request)
        payload = self._handler(request, len(self.requests))
        return LLMResponse(payload=payload, raw_content="", model="gpt-5-mini", provider="fake")


async def _noop_sleep(_seconds: float) -> None:
    return None


@dataclass
class _Harness:
    uow: SqlAlchemyUnitOfWork
    source: IllustrationSource
    runtime: IllustrationRuntime
    client: _ScriptedClient
    chapter: IllustrationChapter
    book_id: str
    conditions_id: str
    source_sha: str
    generation_id: str
    section_ids: tuple[str, ...]
    document: CanonicalDocument


def _seed_book_with_registry(
    tmp_path: Path,
    *,
    sections_spec: list[tuple[str, str, int, list[tuple[str, str]]]],
    registry_items_spec: list[RegistryItem],
    handler: Any,
    max_per_chapter: int = 3,
    model_prompts: str = "gpt-5-mini",
    style: str = "monochrome_ink",
    policy: IllustrationPolicy | None = None,
    book_id: str = "book-ch",
) -> _Harness:
    db = tmp_path / f"{book_id}.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    source_sha = "d" * 64
    conditions_id = "33333333-3333-4333-8333-333333333333"

    doc_sections: list[DocumentSection] = []
    for sec_id, title, order, blocks_spec in sections_spec:
        blocks = tuple(
            DocumentBlock(
                id=b_id,
                section_id=sec_id,
                type=BlockType.PARAGRAPH,
                order=b_idx,
                text=b_text,
                source_reference=SourceReference(f"Text/{sec_id}.xhtml", f"p[{b_idx}]"),
                support_status=SupportStatus.SUPPORTED,
            )
            for b_idx, (b_id, b_text) in enumerate(blocks_spec)
        )
        doc_sections.append(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                order=order,
                title=title,
                source_resource_path=f"Text/{sec_id}.xhtml",
                blocks=blocks,
            )
        )

    document = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Chapter Novel"),
        source_language="en",
        target_language="ru",
        sections=tuple(doc_sections),
    )

    epub_file = tmp_path / f"{book_id}.epub"
    epub_file.write_bytes(b"fake-epub-ch")
    book = BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Chapter Novel"),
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
        model_deps = _pass_model_dependencies(cond_payload)
        max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])
        for sec in doc_sections:
            narrative = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм повествования.",
                chapter_summary=f"In {sec.title} the protagonists face decisive events in the hall.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(
                    QuotedSceneResponse(
                        start_block_id=sec.blocks[0].id,
                        end_block_id=sec.blocks[-1].id,
                        summary=f"Сцена в {sec.title}.",
                        location="Зал",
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
        tx.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=max_per_chapter,
                style=style,
                model_reference="gpt-5-mini",
                model_prompts=model_prompts,
                policy=policy or IllustrationPolicy(),
            ),
        )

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
    chapter = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)

    with uow.transaction() as tx:
        head = tx.illustrations.get_head(book_id)
        snap = source.snapshot(tx, book_id)
        assert snap.ready and snap.manifest is not None and snap.manifest_sha256 is not None
        assert head.settings_id is not None
        gen, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=head.settings_id,
            request_key=f"req-{book_id}-{head.settings_id}",
            source_sha256=source_sha,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen = tx.illustrations.seal_manifest(
            book_id, gen.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256
        )
        # Re-bind generation_id on provided registry items and persist.
        bound_items = [
            RegistryItem(
                generation_id=gen.id,
                kind=item.kind,
                item_key=item.item_key,
                entity_id=item.entity_id,
                position_key=item.position_key,
                is_back_applicable=item.is_back_applicable,
                payload_sha256=item.payload_sha256,
                payload=item.payload,
            )
            for item in registry_items_spec
        ]
        if bound_items:
            tx.illustrations.upsert_registry_items(gen.id, bound_items)
        gen = tx.illustrations.seal_registry(
            book_id, gen.id, registry_sha256=canonical_sha({"items": [i.payload_sha256 for i in bound_items]})
        )
        gen = tx.illustrations.update_generation_state(
            book_id, gen.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        chapter.plan_chapter_scopes(tx, gen, snap)
        gen_id = gen.id

    return _Harness(
        uow=uow,
        source=source,
        runtime=runtime,
        client=client,
        chapter=chapter,
        book_id=book_id,
        conditions_id=conditions_id,
        source_sha=source_sha,
        generation_id=gen_id,
        section_ids=tuple(s.id for s in doc_sections),
        document=document,
    )


async def _drain_chapter_tasks(harness: _Harness) -> int:
    ran = 0
    while True:
        with harness.uow.transaction() as tx:
            pending = [
                t
                for t in tx.tasks.list_for_book(harness.book_id)
                if t.task_type is TaskType.PREPARE_CHAPTER_ILLUSTRATIONS
                and t.status is TaskStatus.PENDING
            ]
        if not pending:
            break
        for task in pending:
            with harness.uow.transaction() as tx:
                running = task.start()
                tx.tasks.save(running)
            await harness.chapter.run_task(running)
            ran += 1
    return ran


def _entity_item(entity_id: str, name: str, kind: str = "person", aliases: list[str] | None = None) -> RegistryItem:
    pay = {
        "entity_id": entity_id,
        "entity_kind": kind,
        "canonical_name": name,
        "aliases": aliases or [name],
        "mention_count": 2,
        "first_position_key": format_position_key(0, 0, 0),
    }
    return RegistryItem(
        generation_id="placeholder",
        kind=IllustrationRegistryKind.ENTITY,
        item_key=entity_id,
        entity_id=entity_id,
        position_key=TIMELESS_POSITION_KEY,
        is_back_applicable=False,
        payload_sha256=canonical_sha(pay),
        payload=pay,
    )


def _fact_item(
    fact_id: str,
    entity_id: str,
    *,
    section_order: int,
    block_order: int = 0,
    char_start: int = 0,
    temporal_scope: str = "state_change",
    back_applicable: bool = False,
    reveals_future_spoiler: bool = False,
    desc_ru: str,
    desc_en: str,
) -> RegistryItem:
    pos = format_position_key(section_order, block_order, char_start)
    is_back = temporal_scope == "permanent" and back_applicable and not reveals_future_spoiler
    pay = {
        "fact_id": fact_id,
        "entity_id": entity_id,
        "temporal_scope": temporal_scope,
        "back_applicable": back_applicable,
        "reveals_future_spoiler": reveals_future_spoiler,
        "is_back_applicable": is_back,
        "description_ru": desc_ru,
        "description_en": desc_en,
        "block_id": "b-ref",
        "char_start": char_start,
        "char_end": char_start + 5,
        "quote": "quote",
        "position_key": pos,
    }
    return RegistryItem(
        generation_id="placeholder",
        kind=IllustrationRegistryKind.FACT,
        item_key=fact_id,
        entity_id=entity_id,
        position_key=pos,
        is_back_applicable=is_back,
        payload_sha256=canonical_sha(pay),
        payload=pay,
    )


def _anchored_character_items(
    entity: RegistryItem,
    sections_spec: list[tuple[str, str, int, list[tuple[str, str]]]],
    *,
    evidence_names: tuple[str, ...] | None = None,
    appearance_en: str = "Plain silhouette",
) -> tuple[RegistryItem, RegistryItem]:
    names = evidence_names or (entity.raw_payload()["canonical_name"],)
    occurrences = []
    position_keys = []
    for _, _, section_order, blocks in sections_spec:
        for block_order, (block_id, text) in enumerate(blocks):
            for name in names:
                for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text):
                    start, end = match.span()
                    occurrences.append({
                        "occurrence_key": canonical_sha((block_id, start, end, "person")),
                        "block_id": block_id, "char_start": start, "char_end": end,
                    })
                    position_keys.append(format_position_key(section_order, block_order, end))
    cutoff = min(position_keys)
    form = {
        "form_key": "human", "family": "human", "age_band": "adult",
        "known_at_position_key": cutoff,
    }
    entity_payload = {
        **entity.raw_payload(), "schema_version": 2, "occurrences": occurrences,
        "mention_count": len(occurrences), "forms": [form],
    }
    card_payload = {
        "schema_version": 2, "entity_id": entity.item_key,
        "form_key": form["form_key"], "family": form["family"], "age_band": form["age_band"],
        "design_cutoff_position_key": cutoff, "visual_anchor_en": appearance_en,
        "parts": [{
            "slots": ["silhouette"], "description_en": appearance_en,
            "origin": "design_assumption", "fact_ids": [],
            "assumption_ru": "Нейтральное допущение",
        }],
    }
    return (
        replace(entity, payload=entity_payload, payload_sha256=canonical_sha(entity_payload)),
        RegistryItem(
            generation_id=entity.generation_id, kind=IllustrationRegistryKind.DESIGN,
            item_key=f"card:{entity.item_key}:human", entity_id=entity.item_key,
            position_key=cutoff, is_back_applicable=False,
            payload_sha256=canonical_sha(card_payload), payload=card_payload,
        ),
    )


def _anchored_fact_item(item: RegistryItem, slot: str, *, operation: str = "set") -> RegistryItem:
    payload = {
        **item.raw_payload(), "schema_version": 2, "slots": [slot], "operation": operation,
        "known_at_position_key": item.position_key, "form_key": "human",
    }
    return replace(item, payload=payload, payload_sha256=canonical_sha(payload))

def _fact_test_candidate(
    data: dict[str, Any],
    action: TextEvidenceDTO,
    participant: TextEvidenceDTO,
) -> IllustrationCandidatesV2Response:
    return IllustrationCandidatesV2Response(
        scene_id=data["scene_id"],
        events=(
            IllustrationCandidateEventV2DTO(
                event_id="ev-1",
                title_ru="Ключевой кадр",
                event_ru="Героиня появляется в кадре.",
                significance_ru="Важная сцена",
                event_kind="action",
                action=action,
                participants=(participant,),
                location_names=(),
                insert_after_block_id=None,
            ),
        ),
        zero_reason_ru=None,
        covered_source_unit_ids=tuple(block["source_unit_id"] for block in data["blocks"]),
        complete=True,
    )


def _fact_test_handler(
    action: str,
    *,
    action_block: int = 0,
    participant_block: int = 0,
) -> Any:
    def reply(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            assert req.contract_version == 2
            act = data["blocks"][action_block]
            actor = data["blocks"][participant_block]
            return _fact_test_candidate(
                data,
                TextEvidenceDTO(act["block_id"], act["text"], action, 1),
                TextEvidenceDTO(actor["block_id"], actor["text"], "Alice", 1),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        assert req.contract_version == 2
        return IllustrationPromptV2Response(
            "Subject 1 pauses", "Centered in the frame", "Indoors", "Medium shot", "Soft shadows",
            caption_en="Alice pauses inside the quiet room",
        )

    return reply


def _fact_test_moment(harness: _Harness, section_id: str) -> dict[str, Any]:
    with harness.uow.read_transaction() as tx:
        scope, = tx.illustrations.list_scopes(
            harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id=section_id,
        )
        assert scope.state is IllustrationScopeState.ACCEPTED and scope.payload is not None
        moment, = scope.payload["moments"]
        return dict(moment)


async def test_later_scar_not_in_early_prompt(tmp_path: Path) -> None:
    sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Alice entered the quiet stone hall.")]),
        ("sec-5", "Chapter 6", 5, [("b-5", "Alice entered the courtyard with a fresh scar.")]),
    ]
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-early-cloak", "ent-alice", section_order=0, temporal_scope="episodic",
                    desc_ru="В тёмном дорожном плаще", desc_en="Dark travelling cloak",
                ),
                "upper",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-later-scar", "ent-alice", section_order=5,
                    desc_ru="Со шрамом на левой щеке", desc_en="Jagged scar on the left cheek",
                ),
                "mark",
            ),
        ],
        handler=_fact_test_handler("Alice entered"),
    )
    await _drain_chapter_tasks(harness)

    early = _fact_test_moment(harness, "sec-0")
    assert tuple(early["character_descriptions"][0]["fact_ids"]) == ("f-early-cloak",)
    assert "Dark travelling cloak" in early["prompt_en"]
    assert "scar" not in early["prompt_en"].casefold()
    late = _fact_test_moment(harness, "sec-5")
    assert tuple(late["character_descriptions"][0]["fact_ids"]) == ("f-later-scar",)
    assert "Jagged scar" in late["prompt_en"]


async def test_position_key_numeric_order_blocks_ch10_leak_into_ch2(tmp_path: Path) -> None:
    sections = [
        ("sec-2", "Chapter 2", 2, [("b-2", "Alice crossed the wooden footbridge.")]),
        ("sec-10", "Chapter 10", 10, [("b-10", "Alice crossed the iron bridge wearing armor.")]),
    ]
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-ch2", "ent-alice", section_order=2,
                    desc_ru="В шерстяной шали", desc_en="Wool shawl",
                ),
                "upper",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-ch10", "ent-alice", section_order=10,
                    desc_ru="В стальных доспехах", desc_en="Steel plate armor",
                ),
                "upper",
            ),
        ],
        handler=_fact_test_handler("Alice crossed"),
    )
    await _drain_chapter_tasks(harness)

    early = _fact_test_moment(harness, "sec-2")
    assert tuple(early["character_descriptions"][0]["fact_ids"]) == ("f-ch2",)
    assert "Steel plate armor" not in early["prompt_en"]
    late = _fact_test_moment(harness, "sec-10")
    assert tuple(late["character_descriptions"][0]["fact_ids"]) == ("f-ch10",)


async def test_action_evidence_end_includes_facts_after_earlier_participant_evidence(
    tmp_path: Path,
) -> None:
    sections = [
        (
            "sec-0", "Chapter 1", 0,
            [
                ("b-0", "Alice grabbed her lantern from the hook."),
                ("b-1", "She fastened a heavy dark cloak over her shoulders."),
                ("b-2", "Then she stepped outside into the storm. She got a scar."),
            ],
        )
    ]
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-b1-cloak", "ent-alice", section_order=0, block_order=1,
                    desc_ru="Тёмный плащ", desc_en="Heavy dark cloak",
                ),
                "upper",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-b2-scar", "ent-alice", section_order=0, block_order=2, char_start=53,
                    desc_ru="Шрам", desc_en="Jagged scar",
                ),
                "mark",
            ),
        ],
        handler=_fact_test_handler("stepped outside", action_block=2),
    )
    await _drain_chapter_tasks(harness)

    moment = _fact_test_moment(harness, "sec-0")
    assert tuple(moment["character_descriptions"][0]["fact_ids"]) == ("f-b1-cloak",)
    assert "Heavy dark cloak" in moment["prompt_en"]
    assert "scar" not in moment["prompt_en"].casefold()
    winner, = harness.chapter.selection.selected_moments(
        harness.generation_id, "sec-0",
    ).winners
    assert winner.event_position_key == format_position_key(0, 2, len("Then she stepped outside"))
    assert [anchor.block_id for anchor in winner.anchors] == ["b-2"]


async def test_contradictory_facts_preserved_separately_and_latest_slot_resolved(
    tmp_path: Path,
) -> None:
    sections = [("sec-0", "Chapter 1", 0, [("b-0", "Alice gazed out the narrow window.")])]
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-narrow", "ent-alice", section_order=0, char_start=6,
                    temporal_scope="permanent", desc_ru="Узкие глаза", desc_en="Narrow eyes",
                ),
                "face",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-round", "ent-alice", section_order=0, char_start=8,
                    temporal_scope="permanent", desc_ru="Круглые глаза", desc_en="Round eyes",
                ),
                "face",
            ),
        ],
        handler=_fact_test_handler("gazed out the narrow window"),
    )
    await _drain_chapter_tasks(harness)

    with harness.uow.read_transaction() as tx:
        facts, _ = tx.illustrations.query_registry_items(
            harness.generation_id, kind=IllustrationRegistryKind.FACT, entity_id="ent-alice",
        )
        assert {item.item_key for item in facts} == {"f-narrow", "f-round"}
    moment = _fact_test_moment(harness, "sec-0")
    assert tuple(moment["character_descriptions"][0]["fact_ids"]) == ("f-round",)
    assert "Round eyes" in moment["prompt_en"]
    assert "Narrow eyes" not in moment["prompt_en"]


async def test_backward_propagation_query_requires_invariance_and_no_spoiler(
    tmp_path: Path,
) -> None:
    from linguary.application.illustration_chapter import _load_all_registry_items

    sections = [("sec-0", "Chapter 1", 0, [("b-0", "Alice sat quietly near the hearth.")])]
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-perm-ok", "ent-alice", section_order=7, temporal_scope="permanent",
                    back_applicable=True, desc_ru="Высокого роста", desc_en="Tall stature",
                ),
                "silhouette",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-perm-spoiler", "ent-alice", section_order=8, temporal_scope="permanent",
                    back_applicable=True, reveals_future_spoiler=True,
                    desc_ru="Родимое пятно", desc_en="Royal birthmark",
                ),
                "mark",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-state-late", "ent-alice", section_order=6, temporal_scope="state_change",
                    back_applicable=True, desc_ru="Повязка на руке", desc_en="Bandage on arm",
                ),
                "mark",
            ),
        ],
        handler=_fact_test_handler("Alice sat"),
    )

    with harness.uow.read_transaction() as tx:
        legacy_visible = _load_all_registry_items(
            tx, harness.generation_id, kind=IllustrationRegistryKind.FACT, entity_id="ent-alice",
            max_position_key=format_position_key(0, 0, len("Alice sat")),
            include_back_applicable=True,
        )
        assert [item.item_key for item in legacy_visible] == ["f-perm-ok"]

    await _drain_chapter_tasks(harness)
    current = _fact_test_moment(harness, "sec-0")
    assert tuple(current["character_descriptions"][0]["fact_ids"]) == ()
    assert "Plain silhouette" in current["prompt_en"]
    assert "Tall stature" not in current["prompt_en"]


def test_ambiguous_identity_remains_separate() -> None:
    entities = [
        {"entity_id": "ent-john-1", "entity_kind": "person", "canonical_name": "John", "aliases": ["John"]},
        {"entity_id": "ent-john-2", "entity_kind": "person", "canonical_name": "John", "aliases": ["John"]},
    ]
    amb_card = SelectedMomentCard(
        candidate_id="c-amb",
        section_id="sec-0",
        scene_id="s1",
        title_ru="Встреча с Джоном",
        event_ru="Джон входит в комнату.",
        significance_ru="Важный вход",
        reason_ru="Выбрано",
        event_kind="entry",
        event_position_key=format_position_key(0, 0, 0),
        anchors=(SelectedAnchor("b-0", 0, 4, "John", format_position_key(0, 0, 0)),),
        insert_after_block_id="b-0",
        participant_names=("John",),
        location_names=(),
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
    )
    bound, zero_reason = resolve_moments_with_shortlist_fallback(
        SelectedMoments("sec-0", winners=(amb_card,), shortlist=(), zero_reason_ru=None),
        entities=entities,
    )
    assert bound == ()
    assert zero_reason is not None and len(zero_reason) > 0


def test_insert_after_last_event_evidence_within_scene_textual_blocks_default_and_validated() -> None:
    blocks = (
        DocumentBlock(id="b-0", section_id="sec-0", type=BlockType.PARAGRAPH, order=0, text="First paragraph text.", source_reference=SourceReference("ch.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED),
        DocumentBlock(id="b-1", section_id="sec-0", type=BlockType.PARAGRAPH, order=1, text="Second paragraph evidence.", source_reference=SourceReference("ch.xhtml", "p[1]"), support_status=SupportStatus.SUPPORTED),
        DocumentBlock(id="b-img", section_id="sec-0", type=BlockType.IMAGE, order=2, text="", source_reference=SourceReference("ch.xhtml", "img[0]"), support_status=SupportStatus.SUPPORTED),
        DocumentBlock(id="b-2", section_id="sec-0", type=BlockType.PARAGRAPH, order=3, text="Third paragraph closing scene.", source_reference=SourceReference("ch.xhtml", "p[2]"), support_status=SupportStatus.SUPPORTED),
    )
    section = DocumentSection(id="sec-0", document_id="book-1", order=0, title="Ch 1", source_resource_path="ch.xhtml", blocks=blocks)
    anchors = (SourceAnchor("b-0", 0, 5, "First"), SourceAnchor("b-1", 0, 6, "Second"))

    # None -> deterministic default is last evidence block ("b-1").
    assert resolve_insert_after_block_id(None, anchors=anchors, scene_end_block_id="b-2", section=section) == "b-1"
    # Valid block within [b-1, b-2] -> accepted.
    assert resolve_insert_after_block_id("b-2", anchors=anchors, scene_end_block_id="b-2", section=section) == "b-2"
    # Earlier than last evidence ("b-0") -> rejected!
    with pytest.raises(IllustrationValidationError):
        resolve_insert_after_block_id("b-0", anchors=anchors, scene_end_block_id="b-2", section=section)
    # Non-textual IMAGE block ("b-img") -> rejected!
    with pytest.raises(IllustrationValidationError):
        resolve_insert_after_block_id("b-img", anchors=anchors, scene_end_block_id="b-2", section=section)


def test_foreign_anchor_and_block_alias_rejected(tmp_path: Path) -> None:
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[
            ("sec-0", "Chapter 1", 0, [("canon-b0", "Alice opened the heavy door.")]),
            ("sec-1", "Chapter 2", 1, [("canon-b1", "Bob waited in the garden.")]),
        ],
        registry_items_spec=[],
        handler=lambda _r, _n: (_ for _ in ()).throw(AssertionError("unused")),
    )
    with harness.uow.transaction() as tx:
        snap = harness.source.snapshot(tx, harness.book_id)
    sec0 = harness.document.ordered_sections[0]
    scene_id = snap.entries[0].scenes[0].id
    base_prompt = compose_monochrome_prompt("Alice opens the heavy oak door.", ())

    # 1. Foreign anchor from sec-1 -> rejected!
    foreign_moment = ValidatedMoment(
        id="m1",
        scene_id=scene_id,
        title_ru="Дверь",
        reason_ru="Причина",
        event_ru="Событие",
        prompt_en=base_prompt,
        insert_after_block_id="canon-b0",
        anchors=(SourceAnchor("canon-b1", 0, 3, "Bob"),),
    )
    with pytest.raises(IllustrationValidationError):
        validate_moment(
            foreign_moment,
            snapshot=snap,
            section=sec0,
            scene_start_block_id="canon-b0",
            scene_end_block_id="canon-b0",
            registry={},
            event_position_key=format_position_key(0, 0, 0),
        )

    # 2. Local block alias "b1" -> rejected!
    alias_moment = ValidatedMoment(
        id="m2",
        scene_id=scene_id,
        title_ru="Дверь",
        reason_ru="Причина",
        event_ru="Событие",
        prompt_en=base_prompt,
        insert_after_block_id="canon-b0",
        anchors=(SourceAnchor("b1", 0, 5, "Alice"),),
    )
    with pytest.raises(IllustrationValidationError):
        validate_moment(
            alias_moment,
            snapshot=snap,
            section=sec0,
            scene_start_block_id="canon-b0",
            scene_end_block_id="canon-b0",
            registry={},
            event_position_key=format_position_key(0, 0, 0),
        )


async def test_slot_resolution_folds_many_chronological_facts_and_clothing_change_without_fact_scope(
    tmp_path: Path,
) -> None:
    sections = [
        (
            "sec-0",
            "Chapter 1",
            0,
            [
                ("b-0", "Earlier notes about Alice and her wardrobe."),
                ("b-1", "Alice entered the ballroom."),
            ],
        )
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    data["blocks"][-1], action="Alice entered", participants=("Alice",)
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Яркий выход"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return _chapter_prompt_v2(req, "Subject 1 enters the grand ballroom.")
        raise AssertionError(req.kind)

    # Seed 40 chronological facts across slots (>32) including an early travelling coat and a later evening gown.
    other_slots = tuple(slot for slot in VISUAL_SLOT_ORDER if slot != "upper")
    many_facts: list[RegistryItem] = [
        *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
        _anchored_fact_item(
            _fact_item(
                "f-000",
                "ent-alice",
                section_order=0,
                block_order=0,
                char_start=0,
                temporal_scope="permanent",
                desc_ru="Дорожное пальто",
                desc_en="Heavy travelling coat",
            ),
            "upper",
        ),
        *[
            _anchored_fact_item(
                _fact_item(
                    f"f-{i:03d}",
                    "ent-alice",
                    section_order=0,
                    block_order=0,
                    char_start=i,
                    temporal_scope="permanent",
                    desc_ru=f"Деталь {i}",
                    desc_en=f"Visual detail {i}",
                ),
                other_slots[(i - 1) % len(other_slots)],
            )
            for i in range(1, 39)
        ],
        _anchored_fact_item(
            _fact_item(
                "f-039",
                "ent-alice",
                section_order=0,
                block_order=1,
                char_start=0,
                temporal_scope="state_change",
                desc_ru="Тёмное бархатное платье",
                desc_en="Dark velvet evening gown",
            ),
            "upper",
        ),
    ]

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=many_facts,
        handler=_handler,
        policy=IllustrationPolicy(),
    )
    await _drain_chapter_tasks(harness)

    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    moment = _fact_test_moment(harness, "sec-0")
    char = moment["character_descriptions"][0]
    assert len(char["fact_ids"]) <= len(VISUAL_SLOT_ORDER) <= 32
    assert "f-000" not in char["fact_ids"]
    assert "f-039" in char["fact_ids"]
    assert "Dark velvet evening gown" in moment["prompt_en"]
    assert "Heavy travelling coat" not in moment["prompt_en"]


def test_prompt_contains_actual_scoped_descriptions_and_monochrome_directive() -> None:
    app = IllustrationAppearance(
        entity_id="ent-alice",
        name_ru="Алиса",
        description_ru="Короткие тёмные волосы, дорожный плащ",
        description_en="Short dark hair and weathered travelling cloak",
        fact_ids=("f-1",),
    )
    prompt = compose_monochrome_prompt("Alice raises a storm lantern on the pier.", [app])
    assert "Short dark hair and weathered travelling cloak" in prompt
    assert MONOCHROME_INK_DIRECTIVE in prompt


def test_id_only_prompt_without_description_en_rejected(tmp_path: Path) -> None:
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [("b-0", "Alice raised a lantern.")])],
        registry_items_spec=[],
        handler=lambda _r, _n: (_ for _ in ()).throw(AssertionError("unused")),
    )
    with harness.uow.transaction() as tx:
        snap = harness.source.snapshot(tx, harness.book_id)
    sec0 = harness.document.ordered_sections[0]
    scene_id = snap.entries[0].scenes[0].id

    # Prompt only references entity ID "ent-alice" instead of actual description_en -> REJECTED!
    bad_moment = ValidatedMoment(
        id="m-bad",
        scene_id=scene_id,
        title_ru="Фонарь",
        reason_ru="Причина",
        event_ru="Событие",
        prompt_en=f"ent-alice raises a lantern. Style: {MONOCHROME_INK_DIRECTIVE}.",
        insert_after_block_id="b-0",
        anchors=(SourceAnchor("b-0", 0, 5, "Alice"),),
        character_descriptions=(
            IllustrationAppearance(
                entity_id="ent-alice",
                name_ru="Алиса",
                description_ru="Высокая, в сером плаще",
                description_en="Tall figure in a grey cloak",
                fact_ids=(),
            ),
        ),
    )
    with pytest.raises(IllustrationValidationError):
        validate_moment(
            bad_moment,
            snapshot=snap,
            section=sec0,
            scene_start_block_id="b-0",
            scene_end_block_id="b-0",
            registry={},
            event_position_key=format_position_key(0, 0, 0),
        )


def test_fallback_to_shortlist_rechecks_diversity_and_reason_ru_or_zero_when_identity_unresolvable() -> None:
    entities = [
        {"entity_id": "ent-alice", "entity_kind": "person", "canonical_name": "Alice", "aliases": ["Alice"]},
        {"entity_id": "ent-john-1", "entity_kind": "person", "canonical_name": "John", "aliases": ["John"]},
        {"entity_id": "ent-john-2", "entity_kind": "person", "canonical_name": "John", "aliases": ["John"]},
    ]
    w_ok = SelectedMomentCard(
        candidate_id="c-ok",
        section_id="sec-0",
        scene_id="s1",
        title_ru="Алиса у ворот",
        event_ru="Алиса открывает ворота.",
        significance_ru="Начало пути",
        reason_ru="Сильный старт",
        event_kind="entry",
        event_position_key=format_position_key(0, 0, 0),
        anchors=(SelectedAnchor("b-0", 0, 5, "Alice", format_position_key(0, 0, 0)),),
        insert_after_block_id="b-0",
        participant_names=("Alice",),
        location_names=(),
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
    )
    w_amb = SelectedMomentCard(
        candidate_id="c-amb",
        section_id="sec-0",
        scene_id="s2",
        title_ru="Спор с Джоном",
        event_ru="Неясно, какой Джон спорит.",
        significance_ru="Спор",
        reason_ru="Конфликт",
        event_kind="conflict",
        event_position_key=format_position_key(0, 1, 0),
        anchors=(SelectedAnchor("b-1", 0, 4, "John", format_position_key(0, 1, 0)),),
        insert_after_block_id="b-1",
        participant_names=("John",),
        location_names=(),
        scene_start_block_id="b-1",
        scene_end_block_id="b-1",
    )
    # First shortlist candidate conflicts on diversity with w_ok (same scene_id + event_kind)!
    short_dup = SelectedMomentCard(
        candidate_id="c-short-dup",
        section_id="sec-0",
        scene_id="s1",
        title_ru="Алиса снова у ворот",
        event_ru="Повторный кадр у ворот.",
        significance_ru="Повторная значимость",
        reason_ru="старая",
        event_kind="entry",
        event_position_key=format_position_key(0, 0, 10),
        anchors=(SelectedAnchor("b-0", 10, 15, "gates", format_position_key(0, 0, 10)),),
        insert_after_block_id="b-0",
        participant_names=("Alice",),
        location_names=(),
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
    )
    # Second shortlist candidate is distinct and resolvable -> promoted with significance_ru as reason_ru!
    short_good = SelectedMomentCard(
        candidate_id="c-short-good",
        section_id="sec-0",
        scene_id="s3",
        title_ru="Алиса находит карту",
        event_ru="Алиса разворачивает старую карту.",
        significance_ru="Ключевая находка главы",
        reason_ru="старая",
        event_kind="discovery",
        event_position_key=format_position_key(0, 2, 0),
        anchors=(SelectedAnchor("b-2", 0, 5, "Alice", format_position_key(0, 2, 0)),),
        insert_after_block_id="b-2",
        participant_names=("Alice",),
        location_names=(),
        scene_start_block_id="b-2",
        scene_end_block_id="b-2",
    )

    bound, zero_reason = resolve_moments_with_shortlist_fallback(
        SelectedMoments("sec-0", winners=(w_ok, w_amb), shortlist=(short_dup, short_good), zero_reason_ru=None),
        entities=entities,
    )
    assert zero_reason is None
    assert [c.candidate_id for c, _, _ in bound] == ["c-ok", "c-short-good"]
    assert bound[1][0].reason_ru == "Ключевая находка главы"


def _chapter_event_v2(
    block: dict[str, Any],
    *,
    event_id: str = "ev-1",
    action: str | None = None,
    participants: tuple[str, ...] = (),
) -> IllustrationCandidateEventV2DTO:
    return IllustrationCandidateEventV2DTO(
        event_id, "Действие", "Ключевой эпизод главы.", "Важное событие.", "action",
        TextEvidenceDTO(block["block_id"], block["text"], action or block["text"].strip(), 1),
        tuple(TextEvidenceDTO(block["block_id"], block["text"], name, 1) for name in participants),
        (), block["block_id"],
    )


def _chapter_candidates_v2(
    request: LLMRequest[Any], *events: IllustrationCandidateEventV2DTO,
) -> IllustrationCandidatesV2Response:
    assert request.contract_version == 2
    data = json.loads(request.input_text)
    return IllustrationCandidatesV2Response(
        data["scene_id"], events, None if events else "Тихая описательная глава.",
        tuple(block["source_unit_id"] for block in data["blocks"]), True,
    )


def _chapter_prompt_v2(
    request: LLMRequest[Any],
    action: str,
    caption_en: str = "A quiet moment in the chapter",
) -> IllustrationPromptV2Response:
    assert request.contract_version == 2
    return IllustrationPromptV2Response(
        action, "Foreground", "Stone surroundings", "Wide view", "Soft shadows",
        caption_en=caption_en,
    )


async def test_analysis_pass_mirror_uses_book_conditions_id_under_fk_on_and_analyze_chapter_filters_pass_kind(
    tmp_path: Path,
) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req)
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [("b-0", "Rain fell softly all afternoon.")])],
        registry_items_spec=[],
        handler=_handler,
    )
    await _drain_chapter_tasks(harness)

    with harness.uow.transaction() as tx:
        mirror = tx.analyses.get_pass(
            harness.book_id,
            "sec-0",
            AnalysisPassKind.ILLUSTRATION_PREP,
            scope_key=harness.generation_id,
        )
        assert mirror is not None
        assert mirror.conditions_id == harness.conditions_id
        decoded = decode_pass(mirror.payload, pass_kind=AnalysisPassKind.ILLUSTRATION_PREP)
        assert isinstance(decoded, ChapterIllustrationPlan)
        assert decoded.zero_reason_ru == "Тихая описательная глава."
        assert decode_illustration_pass(encode_illustration_pass(decoded)) == decoded

        # Verify list_passes_for_section filters strictly by pass_kind!
        narrative_only = tx.analyses.list_passes_for_section(
            harness.book_id, "sec-0", pass_kind=AnalysisPassKind.NARRATIVE
        )
        assert all(p.pass_kind is AnalysisPassKind.NARRATIVE for p in narrative_only)
        assert len(narrative_only) == 1
        ill_only = tx.analyses.list_passes_for_section(
            harness.book_id, "sec-0", pass_kind=AnalysisPassKind.ILLUSTRATION_PREP
        )
        assert len(ill_only) == 1


async def test_limit_or_model_or_style_profile_change_only_rebuilds_prompt_parts(
    tmp_path: Path,
) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req, _chapter_event_v2(data["blocks"][0], action="Alice stepped"))
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Хороший кадр"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return _chapter_prompt_v2(req, "A figure steps onto the stone porch.")
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [("b-0", "Alice stepped onto the porch.")])],
        registry_items_spec=[],
        handler=_handler,
        max_per_chapter=3,
    )
    await _drain_chapter_tasks(harness)
    first_kinds = [r.kind for r in harness.client.requests]
    assert LLMResponseKind.ILLUSTRATION_CANDIDATES in first_kinds
    assert LLMResponseKind.ILLUSTRATION_SELECTION in first_kinds
    assert LLMResponseKind.ILLUSTRATION_PROMPT in first_kinds
    calls_after_gen1 = len(harness.client.requests)

    # Change ONLY max_per_chapter from 3 -> 2 (keeping same model_prompts and registry):
    # CANDIDATES and PROMPT fingerprints are UNCHANGED -> reused; only SELECTION re-runs!
    with harness.uow.transaction() as tx:
        tx.illustrations.revoke_generation(
            harness.book_id, harness.generation_id, reason_code="settings_changed"
        )
        rev2 = tx.illustrations.save_settings(
            harness.book_id,
            expected_revision=1,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        snap = harness.source.snapshot(tx, harness.book_id)
        assert snap.manifest is not None and snap.manifest_sha256 is not None
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=rev2.id,
            request_key=f"req-gen2-{rev2.id}",
            source_sha256=harness.source_sha,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(
            harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256
        )
        gen2 = tx.illustrations.seal_registry(
            harness.book_id, gen2.id, registry_sha256=canonical_sha({"items": []})
        )
        gen2 = tx.illustrations.update_generation_state(
            harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        harness.chapter.plan_chapter_scopes(tx, gen2, snap)

    await _drain_chapter_tasks(harness)
    second_kinds = [r.kind for r in harness.client.requests[calls_after_gen1:]]
    # Reference stages (EXTRACT/ALIAS/DESIGN) were NEVER called; CANDIDATES & PROMPT were reused!
    assert LLMResponseKind.ILLUSTRATION_EXTRACT not in second_kinds
    assert LLMResponseKind.ILLUSTRATION_CANDIDATES not in second_kinds
    assert second_kinds == [LLMResponseKind.ILLUSTRATION_SELECTION]


def _design_item(
    entity_id: str,
    trait: str,
    *,
    desc_ru: str,
    desc_en: str,
    assumption_ru: str,
    entity_kind: str = "person",
) -> RegistryItem:
    pay = {
        "entity_id": entity_id,
        "entity_kind": entity_kind,
        "trait": trait,
        "description_ru": desc_ru,
        "description_en": desc_en,
        "assumption_ru": assumption_ru,
    }
    return RegistryItem(
        generation_id="placeholder",
        kind=IllustrationRegistryKind.DESIGN,
        item_key=f"{entity_id}:{trait}",
        entity_id=entity_id,
        position_key=TIMELESS_POSITION_KEY,
        is_back_applicable=False,
        payload_sha256=canonical_sha(pay),
        payload=pay,
    )


async def test_anchored_card_parts_override_by_source_facts_and_propagate_assumptions_both_branches(
    tmp_path: Path,
) -> None:
    sections = [("sec-0", "Chapter 1", 0, [("b-0", "Alice met Bob in the quiet hallway.")])]
    prompt_inputs_seen: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    data["blocks"][0], action="Alice met Bob", participants=("Alice", "Bob")
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Ключевая встреча"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_inputs_seen.append(data)
            return _chapter_prompt_v2(req, "Subject 1 speaks with Subject 2 in the hallway.")
        raise AssertionError(req.kind)

    alice_ent, alice_base_card = _anchored_character_items(
        _entity_item("ent-alice", "Alice"), sections
    )
    alice_card_payload = {
        **alice_base_card.raw_payload(),
        "visual_anchor_en": "Slender ink-drawn silhouette, Heavy winter overcoat.",
        "parts": [
            {
                "slots": ["silhouette"],
                "description_en": "Slender ink-drawn silhouette",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Контрастная монохромная подача",
            },
            {
                "slots": ["upper"],
                "description_en": "Heavy winter overcoat",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Лишнее допущение про зимнее пальто",
            },
        ],
    }
    alice_card = replace(
        alice_base_card,
        payload=alice_card_payload,
        payload_sha256=canonical_sha(alice_card_payload),
    )

    bob_ent, bob_base_card = _anchored_character_items(_entity_item("ent-bob", "Bob"), sections)
    bob_card_payload = {
        **bob_base_card.raw_payload(),
        "visual_anchor_en": "Compact silhouette, Short neat hair.",
        "parts": [
            {
                "slots": ["silhouette"],
                "description_en": "Compact silhouette",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": None,
            },
            {
                "slots": ["hair"],
                "description_en": "Short neat hair",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Нейтральная стрижка Боба",
            },
        ],
    }
    bob_card = replace(
        bob_base_card,
        payload=bob_card_payload,
        payload_sha256=canonical_sha(bob_card_payload),
    )

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            alice_ent,
            alice_card,
            bob_ent,
            bob_card,
            _anchored_fact_item(
                _fact_item(
                    "f-alice-cloak",
                    "ent-alice",
                    section_order=0,
                    temporal_scope="episodic",
                    desc_ru="В шерстяном плаще",
                    desc_en="Plain wool cloak",
                ),
                "upper",
            ),
        ],
        handler=_handler,
    )
    await _drain_chapter_tasks(harness)

    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    assert len(prompt_inputs_seen) == 1
    assert "available_design_traits" not in prompt_inputs_seen[0]
    assert prompt_inputs_seen[0]["participants"]["Subject 1"]["source_name"] == "Alice"
    assert prompt_inputs_seen[0]["participants"]["Subject 2"]["source_name"] == "Bob"

    moment = _fact_test_moment(harness, "sec-0")
    prompt_en = moment["prompt_en"]
    chars_by_id = {c["entity_id"]: c for c in moment["character_descriptions"]}

    # Alice's source fact overrides the conflicting `upper` design assumption; `silhouette` stays.
    assert "Slender ink-drawn silhouette" in chars_by_id["ent-alice"]["description_en"]
    assert "Plain wool cloak" in chars_by_id["ent-alice"]["description_en"]
    assert "Heavy winter overcoat" not in chars_by_id["ent-alice"]["description_en"]
    assert "Heavy winter overcoat" not in prompt_en

    # Bob has no facts -> uses his grounded character card parts.
    assert "Compact silhouette" in chars_by_id["ent-bob"]["description_en"]
    assert "Short neat hair" in chars_by_id["ent-bob"]["description_en"]
    assert "Short neat hair" in prompt_en

    # Assumptions contain only kept card assumptions; overridden `upper` assumption is excluded.
    assumps = moment["assumptions_ru"]
    assert "Контрастная монохромная подача" in assumps
    assert "Нейтральная стрижка Боба" in assumps
    assert all("зимнее пальто" not in a for a in assumps)


def test_compose_monochrome_prompt_deduplicates_clauses_and_validate_moment_handles_partial_and_full_coverage(
    tmp_path: Path,
) -> None:
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [("b-0", "Harry stepped into the dim hallway.")])],
        registry_items_spec=[],
        handler=lambda _r, _n: (_ for _ in ()).throw(AssertionError("unused")),
    )
    with harness.uow.transaction() as tx:
        snap = harness.source.snapshot(tx, harness.book_id)
    sec0 = harness.document.ordered_sections[0]
    scene_id = snap.entries[0].scenes[0].id

    app = IllustrationAppearance(
        entity_id="ent-harry",
        name_ru="Гарри",
        name_en="Harry",
        description_ru="Шрам-молния на лбу; контрастная штриховка тушью",
        description_en="lightning-shaped scar on forehead; dark ink crosshatching",
    )

    # 1. Clause 1 covered in scene_composition_en, clause 2 missing -> only clause 2 in Visual details!
    partial_prompt = compose_monochrome_prompt(
        "Harry with a lightning-shaped scar on his forehead stands in the doorway.",
        [app],
    )
    assert "Visual details: Harry: dark ink crosshatching." in partial_prompt
    assert partial_prompt.lower().count("lightning-shaped scar") == 1
    validated_partial = validate_moment(
        ValidatedMoment(
            id="m-partial",
            scene_id=scene_id,
            title_ru="В дверях",
            reason_ru="Причина",
            event_ru="Событие",
            prompt_en=partial_prompt,
            insert_after_block_id="b-0",
            anchors=(SourceAnchor("b-0", 0, 5, "Harry"),),
            character_descriptions=(app,),
        ),
        snapshot=snap,
        section=sec0,
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
        registry={},
        event_position_key=format_position_key(0, 0, 0),
    )
    assert validated_partial.prompt_en == partial_prompt

    # 2. All clauses covered in scene_composition_en -> no Visual details section at all, still valid!
    full_prompt = compose_monochrome_prompt(
        "Harry with a lightning-shaped scar on his forehead rendered in dark ink crosshatching.",
        [app],
    )
    assert "Visual details:" not in full_prompt
    validate_moment(
        ValidatedMoment(
            id="m-full",
            scene_id=scene_id,
            title_ru="В дверях",
            reason_ru="Причина",
            event_ru="Событие",
            prompt_en=full_prompt,
            insert_after_block_id="b-0",
            anchors=(SourceAnchor("b-0", 0, 5, "Harry"),),
            character_descriptions=(app,),
        ),
        snapshot=snap,
        section=sec0,
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
        registry={},
        event_position_key=format_position_key(0, 0, 0),
    )

    # 3. Prefix non-match guard: "scarf" must NOT suppress a clause requiring "scar" (multi-word or single-word)!
    scar_app = IllustrationAppearance(
        entity_id="ent-harry",
        name_ru="Гарри",
        name_en="Harry",
        description_ru="Шрам на лбу",
        description_en="jagged scar on forehead",
    )
    scarf_prompt = compose_monochrome_prompt(
        "Harry wears a jagged wool scarf across his forehead.",
        [scar_app],
    )
    assert "Visual details: Harry: jagged scar on forehead." in scarf_prompt

    single_word_scar_app = IllustrationAppearance(
        entity_id="ent-harry",
        name_ru="Гарри",
        name_en="Harry",
        description_ru="Шрам; тёмный плащ",
        description_en="scar; dark cloak",
    )
    single_word_scar_prompt = compose_monochrome_prompt(
        "A boy wearing a scarf and a dark cloak.",
        [single_word_scar_app],
    )
    assert "Visual details: Harry: scar." in single_word_scar_prompt

    # 4. Symmetric 4-letter singular/plural matching ("coat" <-> "coats").
    coat_app = IllustrationAppearance(
        entity_id="ent-harry",
        name_ru="Гарри",
        name_en="Harry",
        description_ru="Тёмное пальто",
        description_en="dark wool coat",
    )
    coats_prompt = compose_monochrome_prompt(
        "Figures wearing dark wool coats stand by the gate.",
        [coat_app],
    )
    assert "Visual details:" not in coats_prompt

    # 5. Semicolon-only description_en is rejected consistently by compose_monochrome_prompt.
    semicolon_only = IllustrationAppearance(
        entity_id="ent-harry",
        name_ru="Гарри",
        name_en="Harry",
        description_ru="Пусто",
        description_en="; ;",
    )
    with pytest.raises(IllustrationValidationError):
        compose_monochrome_prompt("Harry stands in the hallway.", [semicolon_only])


def test_materialize_appearances_handles_legacy_none_and_empty_used_keys_fallback() -> None:
    from linguary.application.illustration_chapter import _materialize_appearances_for_prompt

    base_char = IllustrationAppearance(
        entity_id="ent-1",
        name_ru="Гарри",
        name_en="Harry",
        description_ru="Гарри",
        description_en="Harry",
    )
    # 1. Legacy summary with design_traits_by_key=None returns base appearances untouched.
    legacy_chars, legacy_locs = _materialize_appearances_for_prompt(
        [base_char], [], None, ["ent-1:hair"], base_fallback_entity_ids=("ent-1",)
    )
    assert legacy_chars == (base_char,)
    assert legacy_locs == ()

    # 2. Modern summary with used_design_keys=() keeps fallback_en instead of emptying description_en.
    no_traits_chars, _ = _materialize_appearances_for_prompt(
        [base_char],
        [],
        {
            "ent-1:hair": {
                "entity_id": "ent-1",
                "trait": "hair",
                "description_ru": "Тёмные волосы",
                "description_en": "dark hair",
                "assumption_ru": "Волосы",
            }
        },
        [],
        base_fallback_entity_ids=("ent-1",),
    )
    assert no_traits_chars[0].description_en == "Harry"
    assert no_traits_chars[0].assumptions_ru == ()


def test_compute_chapter_fingerprint_uses_v2_kind() -> None:
    entry = SectionManifestEntry(
        section_id="sec-0",
        order=0,
        title="Chapter 1",
        skipped=False,
        skip_reason=None,
        block_digests={"b-0": "a" * 64},
        input_sha256="b" * 64,
        response_sha256="c" * 64,
    )
    fp = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 1},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
    )
    expected_v2 = canonical_sha(
        {
            "kind": "illustration_chapter_v2",
            "registry_sha256": "d" * 64,
            "section_id": "sec-0",
            "block_digests": {"b-0": "a" * 64},
            "input_sha256": "b" * 64,
            "response_sha256": "c" * 64,
            "model_prompts": "gpt-5-mini",
            "route_id": "route-1",
            "style": "monochrome_ink",
            "max_per_chapter": 3,
            "policy": {"policy_version": 1},
        }
    )
    assert fp == expected_v2

    # Explicit None or empty stage_models preserves exact legacy SHA.
    assert (
        compute_chapter_fingerprint(
            entry,
            registry_sha256="d" * 64,
            policy_payload={"policy_version": 1},
            model_prompts="gpt-5-mini",
            route_id="route-1",
            style="monochrome_ink",
            max_per_chapter=3,
            stage_models=None,
        )
        == expected_v2
    )
    assert (
        compute_chapter_fingerprint(
            entry,
            registry_sha256="d" * 64,
            policy_payload={"policy_version": 1},
            model_prompts="gpt-5-mini",
            route_id="route-1",
            style="monochrome_ink",
            max_per_chapter=3,
            stage_models={},
        )
        == expected_v2
    )

    # Non-empty stage_models invalidates legacy fingerprint deterministically across dict orders.
    fp_overridden_a = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 1},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
        stage_models={"candidates": "m-cand", "prompt": "m-prompt"},
    )
    fp_overridden_b = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 1},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
        stage_models={"prompt": "m-prompt", "candidates": "m-cand"},
    )
    assert fp_overridden_a == fp_overridden_b
    assert fp_overridden_a != expected_v2

    # MR 9A: appearance_rules_version=None preserves legacy SHA; explicit version invalidates pre-MR9A CHAPTER cache.
    assert (
        compute_chapter_fingerprint(
            entry,
            registry_sha256="d" * 64,
            policy_payload={"policy_version": 1},
            model_prompts="gpt-5-mini",
            route_id="route-1",
            style="monochrome_ink",
            max_per_chapter=3,
            appearance_rules_version=None,
        )
        == expected_v2
    )
    fp_app_v2 = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 2},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
        appearance_rules_version=2,
    )
    fp_app_legacy = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 2},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
    )
    fp_app_v3 = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 2},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
        appearance_rules_version=3,
    )
    fp_app_v4 = compute_chapter_fingerprint(
        entry,
        registry_sha256="d" * 64,
        policy_payload={"policy_version": 2},
        model_prompts="gpt-5-mini",
        route_id="route-1",
        style="monochrome_ink",
        max_per_chapter=3,
        appearance_rules_version=4,
    )
    assert fp_app_v2 != fp_app_legacy
    assert fp_app_v2 != fp_app_v3
    assert fp_app_v3 != fp_app_v4


def test_resolve_entity_name_prefers_canonical_over_alias_and_preserves_ambiguous() -> None:
    from linguary.application.illustration_chapter import _resolve_entity_name

    entities = [
        {
            "entity_id": "ent-street",
            "entity_kind": "location",
            "canonical_name": "Privet Drive",
            "aliases": [],
        },
        {
            "entity_id": "ent-house",
            "entity_kind": "location",
            "canonical_name": "number four, Privet Drive",
            "aliases": ["Privet Drive", "4 Privet Drive"],
        },
        {
            "entity_id": "ent-john-1",
            "entity_kind": "person",
            "canonical_name": "John",
            "aliases": ["the tall man"],
        },
        {
            "entity_id": "ent-john-2",
            "entity_kind": "person",
            "canonical_name": "John",
            "aliases": ["the tall man"],
        },
    ]
    # Pass 1 (canonical_name) uniquely resolves "Privet Drive" to the street despite alias on house!
    st, ent = _resolve_entity_name("Privet Drive", expected_kind="location", entities=entities)
    assert st == "resolved" and ent is not None and ent["entity_id"] == "ent-street"

    # Pass 2 (aliases) resolves "4 Privet Drive" uniquely to the house!
    st2, ent2 = _resolve_entity_name("4 Privet Drive", expected_kind="location", entities=entities)
    assert st2 == "resolved" and ent2 is not None and ent2["entity_id"] == "ent-house"

    # Duplicate canonical_name remains ambiguous!
    st3, ent3 = _resolve_entity_name("John", expected_kind="person", entities=entities)
    assert st3 == "ambiguous" and ent3 is None

    # Duplicate alias with no canonical match remains ambiguous!
    st4, ent4 = _resolve_entity_name("the tall man", expected_kind="person", entities=entities)
    assert st4 == "ambiguous" and ent4 is None

    # Unknown name is unmatched!
    st5, ent5 = _resolve_entity_name("Hogwarts", expected_kind="location", entities=entities)
    assert st5 == "unmatched" and ent5 is None


async def test_display_name_at_position_prevents_name_spoilers_in_prompt_and_appearances(
    tmp_path: Path,
) -> None:
    sections = [
        (
            "sec-0",
            "Chapter 1",
            0,
            [
                ("b-0", "A tabby cat sat stiffly on the brick wall."),
                ("b-1", "The street grew dark as lamps went out."),
                ("b-2", "Professor McGonagall spoke sharply to the tall wizard."),
            ],
        )
    ]
    prompt_inputs_seen: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            b0, _, b2 = data["blocks"]
            return _chapter_candidates_v2(
                req,
                IllustrationCandidateEventV2DTO(
                    event_id="ev-early",
                    title_ru="Кошка на стене",
                    event_ru="Полосатая кошка сидит на садовой стене.",
                    significance_ru="Загадочное наблюдение",
                    event_kind="observation",
                    action=TextEvidenceDTO(b0["block_id"], b0["text"], "A tabby cat sat", 1),
                    participants=(TextEvidenceDTO(b0["block_id"], b0["text"], "tabby cat", 1),),
                    location_names=(),
                    insert_after_block_id="b-0",
                ),
                IllustrationCandidateEventV2DTO(
                    event_id="ev-late",
                    title_ru="Появление профессора",
                    event_ru="Профессор Макгонагалл обращается к Дамблдору.",
                    significance_ru="Раскрытие личности",
                    event_kind="revelation",
                    action=TextEvidenceDTO(
                        b2["block_id"], b2["text"], "Professor McGonagall spoke", 1
                    ),
                    participants=(
                        TextEvidenceDTO(b2["block_id"], b2["text"], "Professor McGonagall", 1),
                    ),
                    location_names=(),
                    insert_after_block_id="b-2",
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cids = tuple(c["candidate_id"] for c in data["candidates"])
            return IllustrationSelectionResponse(
                selected_candidate_ids=cids,
                selection_reasons_ru=tuple(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Важный кадр")
                    for cid in cids
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_inputs_seen.append(data)
            return _chapter_prompt_v2(req, "Subject 1 pauses on the quiet street.")
        raise AssertionError(req.kind)

    cat_start = len("A ")
    cat_end = cat_start + len("tabby cat")
    prof_end = len("Professor McGonagall")
    cat_pos = format_position_key(0, 0, cat_end)
    prof_pos = format_position_key(0, 2, prof_end)
    mcgonagall_pay = {
        "schema_version": 2,
        "entity_id": "ent-mc",
        "entity_kind": "person",
        "canonical_name": "Professor McGonagall",
        "aliases": ["tabby cat"],
        "alias_first_positions": {
            "tabby cat": format_position_key(0, 0, 0),
            "Professor McGonagall": format_position_key(0, 2, 0),
        },
        "occurrences": [
            {
                "occurrence_key": canonical_sha(("b-0", cat_start, cat_end, "person")),
                "block_id": "b-0",
                "char_start": cat_start,
                "char_end": cat_end,
            },
            {
                "occurrence_key": canonical_sha(("b-2", 0, prof_end, "person")),
                "block_id": "b-2",
                "char_start": 0,
                "char_end": prof_end,
            },
        ],
        "forms": [
            {
                "form_key": "cat",
                "family": "nonhuman",
                "age_band": None,
                "known_at_position_key": cat_pos,
            },
            {
                "form_key": "human",
                "family": "human",
                "age_band": "adult",
                "known_at_position_key": prof_pos,
            },
        ],
        "section_orders": [0],
        "mention_count": 2,
        "first_position_key": format_position_key(0, 0, 0),
    }
    mcgonagall_item = RegistryItem(
        generation_id="placeholder",
        kind=IllustrationRegistryKind.ENTITY,
        item_key="ent-mc",
        entity_id="ent-mc",
        position_key=TIMELESS_POSITION_KEY,
        is_back_applicable=False,
        payload_sha256=canonical_sha(mcgonagall_pay),
        payload=mcgonagall_pay,
    )
    cat_card_pay = {
        "schema_version": 2,
        "entity_id": "ent-mc",
        "form_key": "cat",
        "family": "nonhuman",
        "age_band": None,
        "design_cutoff_position_key": cat_pos,
        "visual_anchor_en": "Slender tabby cat.",
        "parts": [
            {
                "slots": ["silhouette"],
                "description_en": "Slender tabby cat",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Силуэт кошки",
            }
        ],
    }
    human_card_pay = {
        "schema_version": 2,
        "entity_id": "ent-mc",
        "form_key": "human",
        "family": "human",
        "age_band": "adult",
        "design_cutoff_position_key": prof_pos,
        "visual_anchor_en": "Tall stern woman.",
        "parts": [
            {
                "slots": ["silhouette"],
                "description_en": "Tall stern woman",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Силуэт женщины",
            }
        ],
    }
    cat_fact = _fact_item(
        "f-cat",
        "ent-mc",
        section_order=0,
        block_order=0,
        temporal_scope="episodic",
        desc_ru="Полосатая шерсть",
        desc_en="Striped tabby fur",
    )
    cat_fact_payload = {
        **cat_fact.raw_payload(),
        "schema_version": 2,
        "slots": ["surface"],
        "operation": "set",
        "known_at_position_key": cat_fact.position_key,
        "form_key": "cat",
    }

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            mcgonagall_item,
            RegistryItem(
                generation_id="placeholder",
                kind=IllustrationRegistryKind.DESIGN,
                item_key="card:ent-mc:cat",
                entity_id="ent-mc",
                position_key=cat_pos,
                is_back_applicable=False,
                payload_sha256=canonical_sha(cat_card_pay),
                payload=cat_card_pay,
            ),
            RegistryItem(
                generation_id="placeholder",
                kind=IllustrationRegistryKind.DESIGN,
                item_key="card:ent-mc:human",
                entity_id="ent-mc",
                position_key=prof_pos,
                is_back_applicable=False,
                payload_sha256=canonical_sha(human_card_pay),
                payload=human_card_pay,
            ),
            replace(cat_fact, payload=cat_fact_payload, payload_sha256=canonical_sha(cat_fact_payload)),
        ],
        handler=_handler,
        book_id="book-no-name-spoiler",
    )
    await _drain_chapter_tasks(harness)

    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    assert len(prompt_inputs_seen) == 2
    by_action = {p["action_evidence"][0]: p for p in prompt_inputs_seen}
    early_in = by_action["A tabby cat sat"]
    late_in = by_action["Professor McGonagall spoke"]
    assert early_in["participants"]["Subject 1"]["source_name"] == "tabby cat"
    assert early_in["participants"]["Subject 1"]["caption_name"] == "tabby cat"
    assert "McGonagall" in early_in["forbidden_caption_names"]
    assert "scene_summary" not in early_in
    assert "prior_environment_context" not in early_in
    assert "McGonagall" not in json.dumps(
        {k: v for k, v in early_in.items() if k != "forbidden_caption_names"}
    )
    assert late_in["participants"]["Subject 1"]["source_name"] == "Professor McGonagall"

    with harness.uow.transaction() as tx:
        ch = tx.illustrations.list_scopes(
            harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0"
        )[0]
        assert ch.state is IllustrationScopeState.ACCEPTED and ch.payload is not None
        moments = ch.payload["moments"]
        assert len(moments) == 2
        early_char = moments[0]["character_descriptions"][0]
        late_char = moments[1]["character_descriptions"][0]
        assert early_char["name_ru"] == "tabby cat"
        assert early_char["name_en"] == "tabby cat"
        assert "McGonagall" not in moments[0]["prompt_en"]
        assert "Slender tabby cat" in moments[0]["prompt_en"]
        assert "Tall stern woman" not in moments[0]["prompt_en"]
        assert late_char["name_ru"] == "Professor McGonagall"
        assert late_char["name_en"] == "Professor McGonagall"
        assert "Tall stern woman" in moments[1]["prompt_en"]


async def test_depicted_entity_ids_filters_prompt_and_moment_and_validates_owners(
    tmp_path: Path,
) -> None:
    sections = [
        (
            "sec-0",
            "Chapter 1",
            0,
            [("b-0", "Rows of photographs of Dudley stood on the mantelpiece, with no sign of Harry.")],
        )
    ]
    prompt_inputs_seen: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                IllustrationCandidateEventV2DTO(
                    event_id="ev-photos",
                    title_ru="Фотографии на каминной полке",
                    event_ru="На каминной полке стоят фотографии Дадли, а Гарри в кадре нет.",
                    significance_ru="Контраст отношения семьи",
                    event_kind="detail",
                    action=TextEvidenceDTO(
                        data["blocks"][0]["block_id"],
                        data["blocks"][0]["text"],
                        "photographs of Dudley",
                        1,
                    ),
                    # Only depicted participant Dudley is grounded; absent Harry is omitted.
                    participants=(
                        TextEvidenceDTO(
                            data["blocks"][0]["block_id"],
                            data["blocks"][0]["text"],
                            "Dudley",
                            1,
                        ),
                    ),
                    location_names=(),
                    insert_after_block_id="b-0",
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Яркая деталь"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_inputs_seen.append(data)
            return _chapter_prompt_v2(
                req, "Framed photographs of Subject 1 line the mantelpiece."
            )
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-dudley", "Dudley"), sections),
            *_anchored_character_items(_entity_item("ent-harry", "Harry"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-dudley",
                    "ent-dudley",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Пухлый мальчик",
                    desc_en="Plump boy",
                ),
                "silhouette",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-harry",
                    "ent-harry",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Шрам-молния на лбу",
                    desc_en="Lightning-shaped scar on forehead",
                ),
                "mark",
            ),
        ],
        handler=_handler,
        book_id="book-depicted",
    )
    await _drain_chapter_tasks(harness)

    assert len(prompt_inputs_seen) == 1
    assert list(prompt_inputs_seen[0]["participants"]) == ["Subject 1"]
    assert prompt_inputs_seen[0]["participants"]["Subject 1"]["source_name"] == "Dudley"
    assert "Harry" not in json.dumps(prompt_inputs_seen[0])

    moment = _fact_test_moment(harness, "sec-0")
    assert [c["entity_id"] for c in moment["character_descriptions"]] == ["ent-dudley"]
    assert "Plump boy" in moment["prompt_en"]
    assert "Harry" not in moment["prompt_en"]
    assert "scar" not in moment["prompt_en"].casefold()

    # Unit checks for _validate_render_response on legacy depicted_entity_ids & v2 Subject labels
    from linguary.domain.illustrations import IllustrationScope, IllustrationSettingsRevision

    chapter = IllustrationChapter.__new__(IllustrationChapter)
    now = datetime(2026, 11, 26, tzinfo=UTC)
    rev = IllustrationSettingsRevision(
        id="rev-1",
        book_id="book-1",
        revision=1,
        settings_sha256="a" * 64,
        settings=IllustrationSettings(
            enabled=True,
            model_reference="m",
            model_prompts="m",
            policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
        ),
        created_at=now,
    )
    rev_v2 = IllustrationSettingsRevision(
        id="rev-v2",
        book_id="book-1",
        revision=2,
        settings_sha256="b" * 64,
        settings=IllustrationSettings(enabled=True, model_reference="m", model_prompts="m"),
        created_at=now,
    )
    scope = IllustrationScope(
        id="sc-p",
        generation_id="gen-1",
        parent_scope_id=None,
        stage=IllustrationScopeStage.PROMPT,
        scope_key="prompt:sec-0:m1",
        section_id="sec-0",
        section_order=0,
        section_title="Ch 1",
        task_id=None,
        input_sha256="a" * 64,
        state=IllustrationScopeState.RUNNING,
        reason_code=None,
        attempt_id=None,
        output_sha256=None,
        payload=None,
        summary={
            "moment_id": "m1",
            "allowed_fact_ids": ["f-dudley", "f-harry"],
            "allowed_design_keys": ["ent-harry:hair"],
            "design_traits_by_key": {
                "ent-harry:hair": {
                    "key": "ent-harry:hair",
                    "entity_id": "ent-harry",
                    "trait": "hair",
                    "description_ru": "Взъерошенные волосы",
                    "description_en": "messy hair",
                    "assumption_ru": "",
                }
            },
            "characters": [
                IllustrationAppearance("ent-dudley", "Dudley", "Пухлый", "plump boy", ("f-dudley",), (), "Dudley").to_dict(),
                IllustrationAppearance("ent-harry", "Harry", "Шрам", "scar on forehead", ("f-harry",), (), "Harry").to_dict(),
            ],
            "locations": [],
        },
        created_at=now,
        updated_at=now,
    )

    # v2 Subject label validation: unknown Subject 3 rejected; empty characters still-life accepted.
    assert chapter._validate_render_response(
        scope,
        IllustrationPromptV2Response(
            "Subject 3 enters", "Centered", "Indoors", "Wide view", "Soft shadows",
            caption_en="A figure enters the room",
        ),
        rev_v2,
    ).ok is False
    empty_v2_scope = replace(scope, summary={"moment_id": "m1", "characters": []})
    empty_v2_ok = chapter._validate_render_response(
        empty_v2_scope,
        IllustrationPromptV2Response(
            "Framed photographs sit on a shelf", "Centered", "Stone hearth", "Medium shot", "Soft shadows",
            caption_en="Framed photographs sit on a shelf",
        ),
        rev_v2,
    )
    assert empty_v2_ok.ok is True and empty_v2_ok.payload is not None
    assert "Subject 1:" not in empty_v2_ok.payload["prompt_en"]

    # Duplicate depicted_entity_ids -> rejected
    assert chapter._validate_render_response(
        scope,
        IllustrationPromptResponse("m1", "A plump boy.", ("f-dudley",), (), (), ("ent-dudley", "ent-dudley")),
        rev,
    ).ok is False
    # Unknown entity_id -> rejected
    assert chapter._validate_render_response(
        scope,
        IllustrationPromptResponse("m1", "A plump boy.", (), (), (), ("ent-unknown",)),
        rev,
    ).ok is False
    # Fact owner not in depicted_entity_ids -> rejected
    assert chapter._validate_render_response(
        scope,
        IllustrationPromptResponse("m1", "A plump boy.", ("f-harry",), (), (), ("ent-dudley",)),
        rev,
    ).ok is False
    # Design key owner not in depicted_entity_ids -> rejected
    assert chapter._validate_render_response(
        scope,
        IllustrationPromptResponse("m1", "A plump boy.", (), ("ent-harry:hair",), (), ("ent-dudley",)),
        rev,
    ).ok is False
    # Empty depicted_entity_ids=() -> valid still-life/object prompt with no Visual details block
    empty_ok = chapter._validate_render_response(
        scope,
        IllustrationPromptResponse("m1", "A narrow mantelpiece lined with framed photographs.", (), (), (), ()),
        rev,
    )
    assert empty_ok.ok is True and empty_ok.payload is not None
    assert empty_ok.payload["depicted_entity_ids"] == []
    assert "Visual details:" not in empty_ok.payload["prompt_en"]

    # Legacy depicted_entity_ids=None -> backward compatible (keeps both characters)
    legacy_ok = chapter._validate_render_response(
        scope,
        IllustrationPromptResponse("m1", "Two boys stand in the room.", ("f-dudley", "f-harry"), (), (), None),
        rev,
    )
    assert legacy_ok.ok is True and legacy_ok.payload is not None
    assert "depicted_entity_ids" not in legacy_ok.payload
    assert "scar on forehead" in legacy_ok.payload["prompt_en"]


def test_select_english_name_at_position_edge_cases() -> None:
    from linguary.application.illustration_chapter import _select_english_name_at_position

    # Trimmed key with surrounding whitespace + proper name preferred over earlier generic alias
    entity_with_spaces = {
        "canonical_name": "Прайвет-драйв",
        "aliases": ["the street", "Privet Drive"],
        "alias_first_positions": {
            " the street ": "0001:000001:00000001",
            " Privet Drive ": "0001:000002:00000001",
            "Hogwarts": "0002:000001:00000001",
        },
    }
    assert (
        _select_english_name_at_position(
            entity_with_spaces, "0001:000005:00000001", "Прайвет-драйв"
        )
        == "Privet Drive"
    )
    # Empty alias_first_positions falls back to _select_english_name(entity)
    entity_empty_map = {
        "canonical_name": "Прайвет-драйв",
        "aliases": ["Privet Drive"],
        "alias_first_positions": {},
    }
    assert (
        _select_english_name_at_position(
            entity_empty_map, "0001:000005:00000001", "Прайвет-драйв"
        )
        == "Privet Drive"
    )


def test_punctuation_cleanup_and_single_word_clause_with_trailing_dot(tmp_path: Path) -> None:
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [("b-0", "Alice stood at the gate.")])],
        registry_items_spec=[],
        handler=lambda _r, _n: (_ for _ in ()).throw(AssertionError("unused")),
        book_id="book-punct",
    )
    with harness.uow.transaction() as tx:
        snap = harness.source.snapshot(tx, harness.book_id)
    sec0 = harness.document.ordered_sections[0]
    scene_id = snap.entries[0].scenes[0].id

    app = IllustrationAppearance(
        entity_id="ent-alice",
        name_ru="Alice",
        name_en="Alice",
        description_ru="Шрам.; Тёмный плащ.",
        description_en="scar.; dark cloak.",
    )
    prompt = compose_monochrome_prompt("Alice stands beside the gate..", [app])
    assert ".;" not in prompt
    assert ".." not in prompt
    assert "Visual details: Alice: scar; dark cloak." in prompt

    validated = validate_moment(
        ValidatedMoment(
            id="m-punct",
            scene_id=scene_id,
            title_ru="У ворот",
            reason_ru="Причина",
            event_ru="Событие",
            prompt_en=prompt,
            insert_after_block_id="b-0",
            anchors=(SourceAnchor("b-0", 0, 5, "Alice"),),
            character_descriptions=(app,),
        ),
        snapshot=snap,
        section=sec0,
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
        registry={},
        event_position_key=format_position_key(0, 0, 0),
    )
    assert validated.prompt_en == prompt


def test_display_name_ru_at_position_and_old_entity_compat() -> None:
    from linguary.application.illustration_chapter import (
        _display_name_ru_at_position,
        _resolve_entity_name,
    )

    # Old ENTITY without glossary_translation_ru / alias_translations_ru works without KeyError.
    old_entity = {
        "entity_id": "ent-old",
        "entity_kind": "person",
        "canonical_name": "Nick",
        "aliases": ["the boy"],
    }
    assert _display_name_ru_at_position(old_entity, format_position_key(0, 0, 0), "Nick") == "Nick"

    # New ENTITY with glossary_translation_ru & alias_translations_ru localizes non-spoiler names.
    new_entity = {
        "entity_id": "ent-nick",
        "entity_kind": "person",
        "canonical_name": "Nick",
        "aliases": ["the boy", "Chocolate Boy"],
        "glossary_translation_ru": "Ник",
        "alias_translations_ru": {
            "Nick": "Ник",
            "Chocolate Boy": "Шоколадный мальчик",
        },
    }
    # Early anonymous alias without translation does NOT spoil "Ник"!
    assert _display_name_ru_at_position(new_entity, format_position_key(0, 0, 0), "the boy") == "the boy"
    # Revealed canonical name localizes to "Ник".
    assert _display_name_ru_at_position(new_entity, format_position_key(1, 0, 0), "Nick") == "Ник"
    # Alias translation works too.
    assert (
        _display_name_ru_at_position(new_entity, format_position_key(1, 38, 0), "Chocolate Boy")
        == "Шоколадный мальчик"
    )

    # Defensive stripping of "(aliases: ...)" suffix in _resolve_entity_name.
    st, ent = _resolve_entity_name(
        "Nick (aliases: the boy, Chocolate Boy)",
        expected_kind="person",
        entities=[new_entity],
    )
    assert st == "resolved" and ent is not None and ent["entity_id"] == "ent-nick"


async def test_chapter_glossary_terms_ru_non_spoiler_localized_appearances_and_wire_budget(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace

    from linguary.application.illustration_context import (
        REPAIR_RESERVE_BYTES,
        IllustrationContext,
        _collect_book_glossary_terms_ru,
        fit_glossary_terms_to_wire_budget,
    )
    from linguary.application.llm_dto import GlossaryCandidateResponse
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.llm_log import LLMCallStage

    # Defensive check: fake tx without glossary attr returns {}.
    assert _collect_book_glossary_terms_ru(SimpleNamespace(), "book-x") == {}

    sections = [
        (
            "sec-0",
            "Chapter 1",
            0,
            [("b-0", "Nick looked at the trees in Everlost while Allie waited nearby.")],
        ),
        (
            "sec-1",
            "Chapter 2",
            1,
            [("b-1", "The McGill sailed across the misty sea.")],
        ),
    ]
    prompt_inputs: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            if blk["block_id"] == "b-1":
                return _chapter_candidates_v2(req)
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    blk,
                    action="Nick looked at the trees in Everlost while Allie waited nearby",
                    participants=("Nick", "Allie"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cids = tuple(c["candidate_id"] for c in data["candidates"])
            return IllustrationSelectionResponse(
                selected_candidate_ids=cids,
                selection_reasons_ru=tuple(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Ключевой кадр")
                    for cid in cids
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_inputs.append(data)
            return _chapter_prompt_v2(req, "Subject 1 and Subject 2 stand among tall trees.")
        raise AssertionError(req.kind)

    nick_base = {
        "entity_id": "ent-nick",
        "entity_kind": "person",
        "canonical_name": "Nick",
        "aliases": [],
        "alias_first_positions": {"Nick": format_position_key(0, 0, 0)},
        "glossary_translation_ru": "Ник",
        "alias_translations_ru": {"Nick": "Ник"},
        "section_orders": [0],
        "mention_count": 2,
        "first_position_key": format_position_key(0, 0, 0),
    }
    # Allie has 0 facts -> verifies fallback description_ru also uses localized name_ru ("Элли")!
    allie_base = {
        "entity_id": "ent-allie",
        "entity_kind": "person",
        "canonical_name": "Allie",
        "aliases": [],
        "alias_first_positions": {"Allie": format_position_key(0, 0, 10)},
        "glossary_translation_ru": "Элли",
        "alias_translations_ru": {"Allie": "Элли"},
        "section_orders": [0],
        "mention_count": 1,
        "first_position_key": format_position_key(0, 0, 10),
    }
    nick_items = _anchored_character_items(
        RegistryItem(
            generation_id="placeholder",
            kind=IllustrationRegistryKind.ENTITY,
            item_key="ent-nick",
            entity_id="ent-nick",
            position_key=TIMELESS_POSITION_KEY,
            is_back_applicable=False,
            payload_sha256=canonical_sha(nick_base),
            payload=nick_base,
        ),
        sections,
        appearance_en="Slender boy",
    )
    allie_items = _anchored_character_items(
        RegistryItem(
            generation_id="placeholder",
            kind=IllustrationRegistryKind.ENTITY,
            item_key="ent-allie",
            entity_id="ent-allie",
            position_key=TIMELESS_POSITION_KEY,
            is_back_applicable=False,
            payload_sha256=canonical_sha(allie_base),
            payload=allie_base,
        ),
        sections,
        appearance_en="Slender girl",
    )
    nick_coat_fact = _anchored_fact_item(
        _fact_item(
            "f-nick-coat",
            "ent-nick",
            section_order=0,
            block_order=0,
            temporal_scope="episodic",
            desc_ru="В тёмном пальто",
            desc_en="Wearing a dark coat",
        ),
        "upper",
    )
    anchored_registry_items = [*nick_items, *allie_items, nick_coat_fact]

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=anchored_registry_items,
        handler=_handler,
        book_id="book-ch-gloss",
    )

    # Seed glossary concepts AND verify NARRATIVE pass (without PEDAGOGICAL) confirms ch0 term and blocks ch1 spoiler!
    with harness.uow.transaction() as tx:
        for cid, src, ru, ctype in (
            ("c-nick", "Nick", "Ник", ConceptType.PERSON),
            ("c-allie", "Allie", "Элли", ConceptType.PERSON),
            ("c-everlost", "Everlost", "Эверлост", ConceptType.PLACE),
            ("c-mcgill", "The McGill", "Макгилл", ConceptType.PERSON),
        ):
            tx.glossary.save(
                TermConcept(
                    id=cid,
                    book_id=harness.book_id,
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
        # Update NARRATIVE passes' glossary_candidates directly in payload to simulate NARRATIVE-only (no PEDAGOGICAL).
        p0 = tx.analyses.get_pass(harness.book_id, "sec-0", AnalysisPassKind.NARRATIVE, scope_key="")
        p1 = tx.analyses.get_pass(harness.book_id, "sec-1", AnalysisPassKind.NARRATIVE, scope_key="")
        assert p0 is not None and p1 is not None
        dec0 = decode_pass(p0.payload, pass_kind=AnalysisPassKind.NARRATIVE)
        dec1 = decode_pass(p1.payload, pass_kind=AnalysisPassKind.NARRATIVE)
        enc0 = encode_pass(
            NarrativeAnalysisResponse(
                translation_instructions=dec0.translation_instructions,
                chapter_summary=dec0.chapter_summary,
                glossary_candidates=(
                    GlossaryCandidateResponse(
                        source_text="Everlost",
                        type=ConceptType.PLACE,
                        suggested_translation="Эверлост",
                        confidence=0.95,
                        model_flagged_review=False,
                    ),
                ),
                context_facts=dec0.context_facts,
                scenes=dec0.scenes,
            )
        )
        enc0["input_suggestions"] = list(p0.payload["input_suggestions"])
        enc0["input_context"] = dict(p0.payload["input_context"])
        enc1 = encode_pass(
            NarrativeAnalysisResponse(
                translation_instructions=dec1.translation_instructions,
                chapter_summary=dec1.chapter_summary,
                glossary_candidates=(
                    GlossaryCandidateResponse(
                        source_text="The McGill",
                        type=ConceptType.PERSON,
                        suggested_translation="Макгилл",
                        confidence=0.95,
                        model_flagged_review=False,
                    ),
                ),
                context_facts=dec1.context_facts,
                scenes=dec1.scenes,
            )
        )
        enc1["input_suggestions"] = list(p1.payload["input_suggestions"])
        enc1["input_context"] = {**dict(p1.payload["input_context"]), "parallel_batch": True}
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=p0.id,
                book_id=p0.book_id,
                section_id=p0.section_id,
                pass_kind=p0.pass_kind,
                scope_key=p0.scope_key,
                input_sha256=p0.input_sha256,
                output_sha256=canonical_sha(enc0),
                conditions_id=p0.conditions_id,
                attempt_id=p0.attempt_id,
                payload=enc0,
            )
        )
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=p1.id,
                book_id=p1.book_id,
                section_id=p1.section_id,
                pass_kind=p1.pass_kind,
                scope_key=p1.scope_key,
                input_sha256=p1.input_sha256,
                output_sha256=canonical_sha(enc1),
                conditions_id=p1.conditions_id,
                attempt_id=p1.attempt_id,
                payload=enc1,
            )
        )

        # Re-seal a fresh generation matching the updated NARRATIVE passes so tasks stay current.
        snap = harness.source.snapshot(tx, harness.book_id)
        head = tx.illustrations.get_head(harness.book_id)
        assert head.settings_id is not None and snap.ready
        assert snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        tx.illustrations.revoke_generation(
            harness.book_id, harness.generation_id, reason_code="source_changed"
        )
        for existing_task in tx.tasks.list_for_book(harness.book_id):
            if existing_task.status in {TaskStatus.PENDING, TaskStatus.RUNNING}:
                tx.tasks.save(existing_task.supersede())
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key="req-ch-gloss-2",
            source_sha256=snap.source_sha256,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(
            harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256
        )
        tx.illustrations.upsert_registry_items(
            gen2.id,
            [dc_replace(item, generation_id=gen2.id) for item in anchored_registry_items],
        )
        gen2 = tx.illustrations.seal_registry(harness.book_id, gen2.id, registry_sha256="c" * 64)
        gen2 = tx.illustrations.update_generation_state(
            harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        harness.generation_id = gen2.id
        harness.chapter.plan_chapter_scopes(tx, gen2, snap)

        # Direct check: ch0 sees Everlost/Nick/Allie, NOT The McGill; ch1 sees all 4.
        assert tx.analyses.list_for_book(harness.book_id) == ()
        terms_ch0 = _collect_book_glossary_terms_ru(
            tx, harness.book_id, generation_id=gen2.id, max_section_order=0
        )
        assert terms_ch0 == {"Allie": "Элли", "Everlost": "Эверлост", "Nick": "Ник"}
        terms_ch1 = _collect_book_glossary_terms_ru(
            tx, harness.book_id, generation_id=gen2.id, max_section_order=1
        )
        assert terms_ch1["The McGill"] == "Макгилл"

    await _drain_chapter_tasks(harness)

    # Check v2 PROMPT stayed anonymous/non-spoiler and localized appearances persisted cleanly.
    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    assert len(prompt_inputs) == 1
    p_in = prompt_inputs[0]
    assert "glossary_terms_ru" not in p_in
    assert "The McGill" not in json.dumps(p_in)
    assert p_in["participants"]["Subject 1"]["source_name"] == "Nick"
    assert p_in["participants"]["Subject 2"]["source_name"] == "Allie"

    moment = _fact_test_moment(harness, "sec-0")
    chars_by_id = {c["entity_id"]: c for c in moment["character_descriptions"]}
    assert chars_by_id["ent-nick"]["name_ru"] == "Ник"
    assert chars_by_id["ent-nick"]["name_en"] == "Nick"
    assert chars_by_id["ent-allie"]["name_ru"] == "Элли"
    assert chars_by_id["ent-allie"]["description_ru"] == "Элли"
    assert chars_by_id["ent-allie"]["name_en"] == "Allie"

    # Wire budget truncation helper truncates glossary_terms_ru smoothly down to {}.
    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert gen is not None
        rev = tx.illustrations.get_settings(harness.book_id, gen.settings_id)
        assert rev is not None
    sizer = harness.runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_CHAPTER)
    many = {f"Word{i:02d}": f"Слово{i:02d}" for i in range(40)}

    def _probe(g: dict[str, str]) -> LLMRequest[Any]:
        pay: dict[str, Any] = {"section_id": "sec-0", "max_select": 2, "candidates": []}
        if g:
            pay["glossary_terms_ru"] = g
        return IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_SELECTION,
            stage=IllustrationScopeStage.SELECTION,
            input_payload=pay,
            book_id=harness.book_id,
            conditions_id=None,
            policy=IllustrationPolicy(
                max_request_bytes=2000 + REPAIR_RESERVE_BYTES,
                repair_reserve_bytes=REPAIR_RESERVE_BYTES,
            ),
        )

    base_size = sizer.measure(_probe({})).size_bytes
    trimmed = fit_glossary_terms_to_wire_budget(
        many,
        build_request=_probe,
        sizer=sizer,
        target_bytes=base_size + 120,
    )
    assert 0 < len(trimmed) < len(many)
    assert sizer.measure(_probe(trimmed)).size_bytes <= base_size + 120

    # If even empty exceeds target, returns {}.
    assert (
        fit_glossary_terms_to_wire_budget(
            many,
            build_request=_probe,
            sizer=sizer,
            target_bytes=max(1, base_size - 10),
        )
        == {}
    )


async def test_anchored_appearance_resolution_monochrome_and_cyrillic_guards(tmp_path: Path) -> None:
    sections = [
        (
            "sec-0",
            "Ch 1",
            0,
            [("b-0", "Alice, Bob, Clara, and Eva met on the stone square.")],
        )
    ]
    seen_prompt_inputs: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    data["blocks"][0],
                    event_id="ev-fp",
                    action="Alice, Bob, Clara, and Eva met",
                    participants=("Alice", "Bob", "Clara", "Eva"),
                ),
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
            seen_prompt_inputs.append(data)
            return _chapter_prompt_v2(
                req, "Subject 1, Subject 2, Subject 3, and Subject 4 stand on the stone square."
            )
        raise AssertionError(req.kind)

    alice_ent, alice_base_card = _anchored_character_items(
        _entity_item("ent-alice", "Alice"), sections
    )
    alice_card_payload = {
        **alice_base_card.raw_payload(),
        "visual_anchor_en": "Plain silhouette, Short dark hair.",
        "parts": [
            *alice_base_card.raw_payload()["parts"],
            {
                "slots": ["hair"],
                "description_en": "Short dark hair",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "нейтральный выбор",
            },
        ],
    }
    alice_card = replace(
        alice_base_card,
        payload=alice_card_payload,
        payload_sha256=canonical_sha(alice_card_payload),
    )

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            alice_ent,
            alice_card,
            *_anchored_character_items(_entity_item("ent-bob", "Bob"), sections),
            *_anchored_character_items(_entity_item("ent-clara", "Clara"), sections),
            *_anchored_character_items(_entity_item("ent-eva", "Eva"), sections),
            # Alice: permanent silhouette fact overrides card silhouette while keeping card `hair`.
            _anchored_fact_item(
                _fact_item(
                    "f-alice-perm",
                    "ent-alice",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Высокого роста",
                    desc_en="Tall stature",
                ),
                "silhouette",
            ),
            # Bob: current-scene episodic fact resolved deterministically without FACT_SCOPE.
            _anchored_fact_item(
                _fact_item(
                    "f-bob-ep",
                    "ent-bob",
                    section_order=0,
                    temporal_scope="episodic",
                    desc_ru="В дорожном плаще",
                    desc_en="Wearing a travelling cloak",
                ),
                "upper",
            ),
            # Clara: chromatic color word ("green") stripped for monochrome_ink deterministically.
            _anchored_fact_item(
                _fact_item(
                    "f-clara-color",
                    "ent-clara",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Яркие зелёные глаза",
                    desc_en="Bright green eyes",
                ),
                "face",
            ),
            # Eva: 2 permanent facts across distinct slots merged in canonical slot order.
            _anchored_fact_item(
                _fact_item(
                    "f-eva-p1",
                    "ent-eva",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Высокого роста",
                    desc_en="Tall stature",
                ),
                "silhouette",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-eva-p2",
                    "ent-eva",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Короткие волосы",
                    desc_en="Short hair",
                ),
                "hair",
            ),
        ],
        handler=_handler,
        book_id="book-fact-fastpath",
    )
    await _drain_chapter_tasks(harness)

    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    assert len(seen_prompt_inputs) == 1
    moment = _fact_test_moment(harness, "sec-0")
    chars_by_id = {c["entity_id"]: c for c in moment["character_descriptions"]}
    assert chars_by_id["ent-alice"]["description_en"] == "Tall stature, Short dark hair."
    assert tuple(chars_by_id["ent-alice"]["fact_ids"]) == ("f-alice-perm",)
    assert "Wearing a travelling cloak" in chars_by_id["ent-bob"]["description_en"]
    assert tuple(chars_by_id["ent-bob"]["fact_ids"]) == ("f-bob-ep",)
    assert "Bright eyes" in chars_by_id["ent-clara"]["description_en"]
    assert "green" not in chars_by_id["ent-clara"]["description_en"].casefold()
    assert "green" not in moment["prompt_en"].casefold()
    assert chars_by_id["ent-eva"]["description_en"] == "Tall stature, Short hair."
    assert tuple(chars_by_id["ent-eva"]["fact_ids"]) == ("f-eva-p1", "f-eva-p2")

    # David: Cyrillic in description_en is rejected deterministically with APPEARANCE_UNRESOLVED!
    david_sections = [("sec-0", "Ch 1", 0, [("b-0", "David stepped into the square.")])]

    def _david_handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(data["blocks"][0], action="David stepped", participants=("David",)),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Ключевой кадр"),
                ),
            )
        raise AssertionError(req.kind)

    david_harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=david_sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-david", "David"), david_sections),
            _anchored_fact_item(
                _fact_item(
                    "f-david-cyr",
                    "ent-david",
                    section_order=0,
                    temporal_scope="permanent",
                    desc_ru="Тёмный плащ",
                    desc_en="Dark плащ",
                ),
                "upper",
            ),
        ],
        handler=_david_handler,
        book_id="book-fact-cyrillic-guard",
    )
    await _drain_chapter_tasks(david_harness)
    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_PROMPT for r in david_harness.client.requests)
    with david_harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(david_harness.book_id, david_harness.generation_id)
        assert gen is not None
        assert gen.state is IllustrationGenerationState.FAILED
        assert gen.reason_code == IllustrationReasonCode.APPEARANCE_UNRESOLVED.value


async def test_prompt_truncated_retry_recovers_on_second_attempt(tmp_path: Path) -> None:
    from linguary.application.ports.llm import LLMResponseFormatError

    prompt_calls = 0
    seen_prompt_repairs: list[tuple[tuple[str | None, str], ...]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req, _chapter_event_v2(data["blocks"][0], action="Alice opened"))
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Ключевой кадр"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_calls += 1
            seen_prompt_repairs.append(req.repair_turns)
            if prompt_calls == 1:
                raise LLMResponseFormatError("truncated prompt response", truncated=True)
            return _chapter_prompt_v2(req, "The heavy iron gate swings inward.")
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Ch 1", 0, [("b-0", "Alice opened the heavy iron gate.")])],
        registry_items_spec=[],
        handler=_handler,
        book_id="book-prompt-trunc-retry",
    )
    await _drain_chapter_tasks(harness)

    assert prompt_calls == 2
    assert seen_prompt_repairs[0] == ()
    assert seen_prompt_repairs[1] and "обрезан по длине" in seen_prompt_repairs[1][0][1]
    with harness.uow.read_transaction() as tx:
        ch = tx.illustrations.list_scopes(
            harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0"
        )[0]
        assert ch.state is IllustrationScopeState.ACCEPTED


async def test_prompt_anchor_quotes_and_technical_assumptions_filtered(tmp_path: Path) -> None:
    from linguary.application.illustration_context import _STAGE_INSTRUCTIONS
    from linguary.application.illustration_validation import filter_non_assumption_placeholders

    # 1. Deterministic filtering of technical keys in assumptions_ru without losing real assumptions.
    filtered = filter_non_assumption_placeholders(
        [
            "Использован ключ attire_default из справочника.",
            "Взято из characters[].description_en для согласованности.",
            "Параметр palette_value задаёт штриховку.",
            "Добавлено по used_design_keys и depicted_entity_ids.",
            "Основано на compact_description_en и description_ru.",
            "Не указан фасон плаща, выбран простой дорожный покрой.",
        ]
    )
    assert filtered == ("Не указан фасон плаща, выбран простой дорожный покрой.",)

    # 2. Prompt stage instructions preserve characters[].description_en AND forbid technical keys in assumptions_ru.
    prompt_instr = _STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "characters[].description_en" in prompt_instr
    assert "attire_default" in prompt_instr
    fact_scope_instr = _STAGE_INSTRUCTIONS[IllustrationScopeStage.FACT_SCOPE]
    assert "транспорт" in fact_scope_instr.casefold()
    assert "деформац" in fact_scope_instr.casefold()

    # 3. The v2 prompt receives verbatim action evidence without 240-char truncation.
    seen_prompt_inputs: list[dict[str, Any]] = []
    prompt_calls = 0
    long_quote = "Alice stepped across the old bridge " + ("under flickering lanterns " * 12)
    assert len(long_quote) > 260

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req, _chapter_event_v2(data["blocks"][0], action=long_quote.strip()))
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Яркий момент"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_calls += 1
            seen_prompt_inputs.append(data)
            return _chapter_prompt_v2(req, "A figure crosses an arched stone bridge beneath dim lanterns.")
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Ch 1", 0, [("b-0", long_quote)])],
        registry_items_spec=[],
        handler=_handler,
        book_id="book-prompt-hygiene",
    )
    await _drain_chapter_tasks(harness)

    assert prompt_calls == 1
    assert len(seen_prompt_inputs) == 1
    anchor_quotes = seen_prompt_inputs[0]["action_evidence"]
    assert anchor_quotes == [long_quote.strip()]

    with harness.uow.read_transaction() as tx:
        ch = tx.illustrations.list_scopes(
            harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0"
        )[0]
        assert ch.payload is not None
        assert ch.payload["moments"][0]["assumptions_ru"] == ()
        assert ch.state is IllustrationScopeState.ACCEPTED


async def test_anchored_multi_slot_resolution_dedup_and_no_future_back_propagation(
    tmp_path: Path,
) -> None:
    sections = [
        (
            "sec-0",
            "Ch 1",
            0,
            [("b-0", "Frank, Grace, Henry, and Iris stood in the stone hall.")],
        )
    ]
    seen_prompt_inputs: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    data["blocks"][0],
                    event_id="ev-mp",
                    action="Frank, Grace, Henry, and Iris stood",
                    participants=("Frank", "Grace", "Henry", "Iris"),
                ),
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
            seen_prompt_inputs.append(data)
            return _chapter_prompt_v2(
                req, "Subject 1, Subject 2, Subject 3, and Subject 4 stand in the vaulted hall."
            )
        raise AssertionError(req.kind)

    grace_slots = ("silhouette", "hair", "face", "upper", "footwear")
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-frank", "Frank"), sections),
            *_anchored_character_items(_entity_item("ent-grace", "Grace"), sections),
            *_anchored_character_items(_entity_item("ent-henry", "Henry"), sections),
            *_anchored_character_items(_entity_item("ent-iris", "Iris"), sections),
            # Frank: duplicate silhouette slot + face + hair -> latest slot wins and canonical order applies.
            _anchored_fact_item(
                _fact_item("f-fr-1", "ent-frank", section_order=0, char_start=0, temporal_scope="permanent", desc_ru="Высокий", desc_en="Tall"),
                "silhouette",
            ),
            _anchored_fact_item(
                _fact_item("f-fr-2", "ent-frank", section_order=0, char_start=1, temporal_scope="permanent", desc_ru="Высокий", desc_en="Tall"),
                "silhouette",
            ),
            _anchored_fact_item(
                _fact_item("f-fr-3", "ent-frank", section_order=0, char_start=2, temporal_scope="permanent", desc_ru="Очки", desc_en="Round glasses"),
                "face",
            ),
            _anchored_fact_item(
                _fact_item("f-fr-4", "ent-frank", section_order=0, char_start=3, temporal_scope="permanent", desc_ru="Борода", desc_en="Short beard"),
                "hair",
            ),
            # Grace: 5 permanent facts across 5 slots -> all 5 resolved deterministically without FACT_SCOPE.
            *[
                _anchored_fact_item(
                    _fact_item(f"f-gr-{i}", "ent-grace", section_order=0, char_start=i, temporal_scope="permanent", desc_ru=f"Черта {i}", desc_en=f"Trait {i}"),
                    slot,
                )
                for i, slot in enumerate(grace_slots)
            ],
            # Henry: later-block back_applicable permanent fact MUST NOT back-propagate into b-0.
            _anchored_fact_item(
                _fact_item("f-he-1", "ent-henry", section_order=0, block_order=0, temporal_scope="permanent", desc_ru="Худой", desc_en="Slender"),
                "silhouette",
            ),
            _anchored_fact_item(
                _fact_item("f-he-2", "ent-henry", section_order=0, block_order=9, temporal_scope="permanent", back_applicable=True, reveals_future_spoiler=False, desc_ru="Шрам", desc_en="Scar"),
                "mark",
            ),
            # Iris: multi-slot permanent facts resolved deterministically without FACT_SCOPE.
            _anchored_fact_item(
                _fact_item("f-ir-1", "ent-iris", section_order=0, char_start=0, temporal_scope="permanent", desc_ru="Плащ", desc_en="Heavy wool cloak"),
                "upper",
            ),
            _anchored_fact_item(
                _fact_item("f-ir-2", "ent-iris", section_order=0, char_start=1, temporal_scope="permanent", desc_ru="Сапоги", desc_en="Muddy leather boots"),
                "footwear",
            ),
        ],
        handler=_handler,
        book_id="book-multi-perm-guards",
    )
    await _drain_chapter_tasks(harness)

    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    assert len(seen_prompt_inputs) == 1
    moment = _fact_test_moment(harness, "sec-0")
    chars_by_id = {c["entity_id"]: c for c in moment["character_descriptions"]}
    assert chars_by_id["ent-frank"]["description_en"] == "Tall, Short beard, Round glasses."
    assert tuple(chars_by_id["ent-frank"]["fact_ids"]) == ("f-fr-2", "f-fr-4", "f-fr-3")
    assert tuple(chars_by_id["ent-grace"]["fact_ids"]) == tuple(f"f-gr-{i}" for i in range(5))
    assert tuple(chars_by_id["ent-henry"]["fact_ids"]) == ("f-he-1",)
    assert "Scar" not in chars_by_id["ent-henry"]["description_en"]
    assert tuple(chars_by_id["ent-iris"]["fact_ids"]) == ("f-ir-1", "f-ir-2")
    assert "Heavy wool cloak" in chars_by_id["ent-iris"]["description_en"]
    assert "Muddy leather boots" in chars_by_id["ent-iris"]["description_en"]


async def test_episodic_facts_isolated_to_current_scene(tmp_path: Path) -> None:
    sections = [
        (
            "sec-0",
            "Ch 1",
            0,
            [
                ("b-0", "Alice pulled on old dirty socks in the cupboard."),
                ("b-1", "Alice stood by the glass holding a folded umbrella."),
            ],
        )
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            b1 = next((b for b in data["blocks"] if b["block_id"] == "b-1"), None)
            if b1 is not None:
                return _chapter_candidates_v2(
                    req,
                    _chapter_event_v2(
                        b1,
                        event_id="ev-zoo",
                        action="Alice stood by the glass",
                        participants=("Alice",),
                    ),
                )
            return _chapter_candidates_v2(req)
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Яркий момент"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return _chapter_prompt_v2(req, "Subject 1 stands near the glass wall.")
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[],
        handler=_handler,
        book_id="book-episodic-scene",
    )
    with harness.uow.transaction() as tx:
        p0 = tx.analyses.list_passes_for_book(
            harness.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key=""
        )[0]
        from dataclasses import replace as dc_replace
        from linguary.application.analysis_pass_cache import decode_pass

        dec0 = decode_pass(p0.payload, pass_kind=AnalysisPassKind.NARRATIVE)
        assert isinstance(dec0, NarrativeAnalysisResponse)
        enc0 = encode_pass(
            NarrativeAnalysisResponse(
                translation_instructions=dec0.translation_instructions,
                chapter_summary=dec0.chapter_summary,
                glossary_candidates=dec0.glossary_candidates,
                context_facts=dec0.context_facts,
                scenes=(
                    QuotedSceneResponse(
                        start_block_id="b-0",
                        end_block_id="b-0",
                        summary="Утро в чулане.",
                        location="Чулан",
                        participants=(),
                        visual_facts=(),
                        visual_assumptions=(),
                        continues_previous_scene=False,
                    ),
                    QuotedSceneResponse(
                        start_block_id="b-1",
                        end_block_id="b-1",
                        summary="У вольера в зоопарке.",
                        location="Зоопарк",
                        participants=(),
                        visual_facts=(),
                        visual_assumptions=(),
                        continues_previous_scene=False,
                    ),
                ),
            )
        )
        enc0["input_suggestions"] = list(p0.payload["input_suggestions"])
        enc0["input_context"] = dict(p0.payload["input_context"])
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=p0.id,
                book_id=p0.book_id,
                section_id=p0.section_id,
                pass_kind=p0.pass_kind,
                scope_key=p0.scope_key,
                input_sha256=p0.input_sha256,
                output_sha256=canonical_sha(enc0),
                conditions_id=p0.conditions_id,
                attempt_id=p0.attempt_id,
                payload=enc0,
            )
        )
        snap = harness.source.snapshot(tx, harness.book_id)
        head = tx.illustrations.get_head(harness.book_id)
        assert head.settings_id is not None and snap.ready
        assert snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        tx.illustrations.revoke_generation(
            harness.book_id, harness.generation_id, reason_code="source_changed"
        )
        for existing_task in tx.tasks.list_for_book(harness.book_id):
            if existing_task.status in {TaskStatus.PENDING, TaskStatus.RUNNING}:
                tx.tasks.save(existing_task.supersede())
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key="req-episodic-2",
            source_sha256=snap.source_sha256,
            source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(
            harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256
        )
        raw_items = [
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            # Earlier scene (b-0) episodic fact -> MUST BE EXCLUDED from scene 1 (starting at b-1)!
            _anchored_fact_item(
                _fact_item(
                    "f-ep-old-scene",
                    "ent-alice",
                    section_order=0,
                    block_order=0,
                    temporal_scope="episodic",
                    desc_ru="В старых носках",
                    desc_en="Wearing old socks",
                ),
                "footwear",
            ),
            # Earlier scene (b-0) outfit state_change -> MUST BE EXCLUDED from scene 1 in v2!
            _anchored_fact_item(
                _fact_item(
                    "f-outfit-old-scene",
                    "ent-alice",
                    section_order=0,
                    block_order=0,
                    temporal_scope="state_change",
                    desc_ru="Школьная мантия",
                    desc_en="School robes",
                ),
                "upper",
            ),
            # Current scene (b-1) episodic fact -> INCLUDED!
            _anchored_fact_item(
                _fact_item(
                    "f-ep-cur-scene",
                    "ent-alice",
                    section_order=0,
                    block_order=1,
                    temporal_scope="episodic",
                    desc_ru="Держит сложенный зонт",
                    desc_en="Holding a folded umbrella",
                ),
                "accessory",
            ),
            # Earlier scene permanent + non-outfit state_change facts -> INCLUDED!
            _anchored_fact_item(
                _fact_item(
                    "f-perm",
                    "ent-alice",
                    section_order=0,
                    block_order=0,
                    temporal_scope="permanent",
                    desc_ru="Круглые очки",
                    desc_en="Round glasses",
                ),
                "face",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-state",
                    "ent-alice",
                    section_order=0,
                    block_order=0,
                    temporal_scope="state_change",
                    desc_ru="Повязка на щеке",
                    desc_en="Bandage on cheek",
                ),
                "mark",
            ),
        ]
        tx.illustrations.upsert_registry_items(
            gen2.id,
            [dc_replace(item, generation_id=gen2.id) for item in raw_items],
        )
        gen2 = tx.illustrations.seal_registry(harness.book_id, gen2.id, registry_sha256="d" * 64)
        gen2 = tx.illustrations.update_generation_state(
            harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        harness.generation_id = gen2.id
        harness.chapter.plan_chapter_scopes(tx, gen2, snap)
    await _drain_chapter_tasks(harness)

    assert all(r.kind is not LLMResponseKind.ILLUSTRATION_FACT_SCOPE for r in harness.client.requests)
    moment = _fact_test_moment(harness, "sec-0")
    seen_prompt_fids = moment["character_descriptions"][0]["fact_ids"]
    assert "f-ep-old-scene" not in seen_prompt_fids
    assert "f-outfit-old-scene" not in seen_prompt_fids
    assert set(seen_prompt_fids) == {"f-perm", "f-state", "f-ep-cur-scene"}
    assert "old socks" not in moment["prompt_en"].casefold()
    assert "School robes" not in moment["prompt_en"]
    assert "Round glasses" in moment["prompt_en"]
    assert "Bandage on cheek" in moment["prompt_en"]
    assert "Holding a folded umbrella" in moment["prompt_en"]


async def test_prompt_speech_bubble_rejected_and_repaired(tmp_path: Path) -> None:
    from linguary.application.illustration_validation import find_speech_bubble_term

    assert find_speech_bubble_term("A dramatic speech balloon floats above him.") == "speech balloon"
    assert find_speech_bubble_term("With thought bubbles and comic captions.") == "thought bubbles"
    assert find_speech_bubble_term("A text box in the corner.") == "text box"
    assert find_speech_bubble_term("A dramatic speech-bubble floats above him.") == "speech-bubble"
    assert find_speech_bubble_term("A text-box in the corner.") == "text-box"
    assert find_speech_bubble_term("A lantern glows softly above the wooden table.") is None

    prompt_calls = 0
    seen_repairs: list[tuple[tuple[str | None, str], ...]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req, _chapter_event_v2(data["blocks"][0], action="Alice cried out"))
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Яркая эмоция"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_calls += 1
            seen_repairs.append(req.repair_turns)
            action = (
                "A speech balloon floats above the figure."
                if prompt_calls == 1 else "A figure leans toward the open window."
            )
            return _chapter_prompt_v2(req, action)
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Ch 1", 0, [("b-0", "Alice cried out beside the open window.")])],
        registry_items_spec=[],
        handler=_handler,
        book_id="book-speech-bubble",
    )
    await _drain_chapter_tasks(harness)

    assert prompt_calls == 2
    assert len(seen_repairs) == 2
    assert any(
        "action_en" in msg and "speech balloon" in msg and "облачка" in msg
        for _, msg in seen_repairs[1]
    )


def test_build_illustration_registry_view_hides_alias_decision_and_keeps_raw_query_all_kinds(
    tmp_path: Path,
) -> None:
    from linguary.application.illustration_view import build_illustration_registry_view

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Ch 1", 0, [("b-0", "Alice walked down the lane.")])],
        registry_items_spec=[
            _entity_item("ent-alice", "Alice"),
            _fact_item("f-1", "ent-alice", section_order=0, desc_ru="Высокая", desc_en="Tall"),
            _design_item("ent-alice", "hair", desc_ru="Волосы", desc_en="Hair", assumption_ru=""),
            RegistryItem(
                generation_id="gen-placeholder",
                kind=IllustrationRegistryKind.ALIAS_DECISION,
                item_key="pair-1",
                entity_id="pair-1",
                position_key=TIMELESS_POSITION_KEY,
                is_back_applicable=False,
                payload_sha256="a" * 64,
                payload={"pair_id": "pair-1", "verdict": "same_entity"},
            ),
        ],
        handler=lambda _req, _n: None,
        book_id="book-reg-filter",
    )

    # Default view (kind=None) returns ENTITY, FACT, DESIGN only (hides ALIAS_DECISION).
    default_view = build_illustration_registry_view(
        harness.uow, harness.book_id, generation_id=harness.generation_id
    )
    assert default_view.pagination.total == 3
    assert {item.kind for item in default_view.items} == {"entity", "fact", "design"}

    # Explicit kind=ALIAS_DECISION returns ALIAS_DECISION.
    alias_view = build_illustration_registry_view(
        harness.uow,
        harness.book_id,
        generation_id=harness.generation_id,
        kind=IllustrationRegistryKind.ALIAS_DECISION,
    )
    assert alias_view.pagination.total == 1
    assert [item.kind for item in alias_view.items] == ["alias_decision"]

    # Raw repository query with kind=None and kinds=None returns ALL 4 kinds (preserves registry_sha256).
    with harness.uow.read_transaction() as tx:
        raw_items, raw_total = tx.illustrations.query_registry_items(
            harness.generation_id, kind=None, limit=50
        )
        assert raw_total == 4
        assert {item.kind for item in raw_items} == {
            IllustrationRegistryKind.ENTITY,
            IllustrationRegistryKind.FACT,
            IllustrationRegistryKind.DESIGN,
            IllustrationRegistryKind.ALIAS_DECISION,
        }




@pytest.mark.parametrize(
    ("case", "failure"),
    [
        ("success", None),
        ("participant_repaired", None),
        ("unknown", "participant_unresolved"),
        ("missing_card", "appearance_unresolved"),
        ("budget", "atomic_input_too_large"),
        ("repair_exhausted", "model_output_invalid"),
    ],
)
async def test_v2_chapter_grounds_participants_and_renders_their_resolved_parts(
    tmp_path: Path, case: str, failure: str | None,
) -> None:
    passages = (
        "Mara the keeper crossed the hall with Ivo. Later, she had a scar.",
        "Mara took off her hat and put on a red checked coat. Mara waved to Ivo.",
        "Mara became a cat. Mara leapt.",
        "Mara returned to her human form. Mara bowed.",
    )
    block_ids = [f"00000000-0000-4000-8000-{i:012d}" for i in range(len(passages))]
    names = ("Mara the keeper", "Mara", "Mara", "Mara")
    actions = ("Mara the keeper crossed the hall with Ivo", "Mara waved to Ivo", "Mara leapt", "Mara bowed")
    human_pos = format_position_key(0, 0, len(names[0]))
    cat_pos = format_position_key(2, 0, len("Mara became a cat"))
    return_pos = format_position_key(3, 0, len("Mara returned to her human form"))
    occurrences = []
    for i, name in enumerate(names):
        start = passages[i].rindex(name)
        end = start + len(name)
        occurrences.append({
            "occurrence_key": canonical_sha((block_ids[i], start, end, "person")),
            "block_id": block_ids[i], "char_start": start, "char_end": end,
        })
    entity = _entity_item("mara", "Mara")
    entity_payload = {
        **entity.raw_payload(), "schema_version": 2, "occurrences": occurrences,
        "mention_count": len(occurrences),
        "forms": [
            {"form_key": "human", "family": "human", "age_band": "adult",
             "form_class_en": "woman", "known_at_position_key": human_pos},
            {"form_key": "cat", "family": "nonhuman", "age_band": None,
             "form_class_en": "cat", "known_at_position_key": cat_pos},
            {"form_key": "human", "family": "human", "age_band": "adult",
             "form_class_en": "woman", "known_at_position_key": return_pos},
        ],
    }

    ivo = _entity_item("ivo", "Ivo")
    ivo_occurrences = []
    for idx, text in enumerate(passages[:2]):
        start = text.index("Ivo")
        ivo_occurrences.append({
            "occurrence_key": canonical_sha((block_ids[idx], start, start + 3, "person")),
            "block_id": block_ids[idx], "char_start": start, "char_end": start + 3,
        })
    ivo_pos = format_position_key(0, 0, passages[0].index("Ivo") + 3)
    ivo_payload = {
        **ivo.raw_payload(), "schema_version": 2, "occurrences": ivo_occurrences,
        "forms": [{"form_key": "human", "family": "human", "age_band": "adult",
                   "form_class_en": "man", "known_at_position_key": ivo_pos}],
    }

    def card(form: str, parts: tuple[tuple[str, str], ...], cutoff: str, *, owner: str = "mara") -> RegistryItem:
        payload = {
            "schema_version": 2, "entity_id": owner, "form_key": form,
            "family": "human" if form == "human" else "nonhuman",
            "age_band": "adult" if form == "human" else None,
            "design_cutoff_position_key": cutoff,
            "visual_anchor_en": ", ".join(desc for _, desc in parts) + ".",
            "parts": [
                {"slots": [slot], "description_en": desc, "origin": "design_assumption",
                 "fact_ids": [], "assumption_ru": "Нейтральное допущение"}
                for slot, desc in parts
            ],
        }
        return RegistryItem(
            generation_id="placeholder", kind=IllustrationRegistryKind.DESIGN,
            item_key=f"card:{owner}:{form}", entity_id=owner, position_key=cutoff,
            is_back_applicable=False, payload_sha256=canonical_sha(payload), payload=payload,
        )

    def fact(
        fact_id: str, block: int, evidence: str, slot: str, operation: str, description: str,
        temporal_scope: str = "permanent",
    ) -> RegistryItem:
        pos = passages[block].index(evidence) + len(evidence)
        item = _fact_item(
            fact_id, "mara", section_order=block, char_start=pos,
            temporal_scope=temporal_scope, back_applicable=True,
            desc_ru="Деталь", desc_en=description,
        )
        payload = {
            **item.raw_payload(), "schema_version": 2, "slots": [slot], "operation": operation,
            "known_at_position_key": item.position_key, "form_key": "human",
        }
        return replace(item, payload=payload, payload_sha256=canonical_sha(payload))

    def reply(req: LLMRequest[Any]) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            block, = data["blocks"]
            quote = block["text"]
            i = passages.index(quote)
            unknown = case == "unknown" or (case == "participant_repaired" and not i and not req.repair_turns)
            evidence = TextEvidenceDTO(block["block_id"], quote, "the hall" if unknown else "Mara", 2 if i else 1)
            # Reverse response order to check binding follows the source range order.
            participants = (TextEvidenceDTO(block["block_id"], quote, "Ivo", 1), evidence) if i < 2 else (evidence,)
            return IllustrationCandidatesV2Response(
                data["scene_id"], (
                    IllustrationCandidateEventV2DTO(
                        "ev", "Действие", "Будущий неожиданный поворот", "Ключевой кадр", "action",
                        TextEvidenceDTO(block["block_id"], quote, actions[i], 1),
                        participants, ("Future Observatory",), block["block_id"],
                    ),
                ), None, (block["source_unit_id"],), True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        if case == "repair_exhausted":
            return IllustrationPromptV2Response(
                "Subject 3 enters", "Centered", "Indoors", "Wide view", "Soft shadows",
                caption_en="A figure enters the room",
            )
        if not req.repair_turns:
            return IllustrationPromptV2Response(
                "Subject 1 has long hair", "Centered", "Indoors", "Wide view", "Soft shadows",
                caption_en="Mara moves through the hall",
            )
        return IllustrationPromptV2Response(
            "Subject 1 moves", "Centered", "Indoors", "Wide view", "Soft shadows",
            caption_en="Mara moves through the hall",
        )

    def handler(req: LLMRequest[Any], _n: int) -> Any:
        return parse_payload(req.kind, json.dumps(asdict(reply(req))), contract_version=req.contract_version)

    extra_facts = [
        fact(slot, 0, "Mara", slot, "set", "A finely stippled surface with subtle tonal variation. " * 9)
        for slot in ("silhouette", "hair", "upper", "lower", "footwear")
    ] if case == "budget" else []
    human_card = [] if case == "missing_card" else [
        card("human", (("headwear", "Wide hat"), ("face", "Even facial contours")), human_pos),
    ]
    policy = IllustrationPolicy(
        policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
        max_request_bytes=5400 if case == "budget" else IllustrationPolicy().max_request_bytes,
    )
    harness = _seed_book_with_registry(
        tmp_path, sections_spec=[
            (f"sec-{i}", f"Chapter {i}", i, [(block_id, text)])
            for i, (block_id, text) in enumerate(zip(block_ids, passages, strict=True))
        ][:1 if failure else len(passages)],
        registry_items_spec=[
            replace(entity, payload=entity_payload, payload_sha256=canonical_sha(entity_payload)),
            replace(ivo, payload=ivo_payload, payload_sha256=canonical_sha(ivo_payload)),
            *human_card, *extra_facts,
            card("cat", (("silhouette", "Small feline silhouette"),), cat_pos),
            card("human", (("silhouette", "Broad silhouette"),), ivo_pos, owner="ivo"),
            fact("scar", 0, "had a scar", "mark", "set", "Jagged scar"),
            fact("hat-off", 1, "took off her hat", "headwear", "clear", "No hat", "state_change"),
            fact("coat", 1, "red checked coat", "upper", "set", "Red checked coat", "state_change"),
        ],
        handler=handler, policy=policy,
    )
    await _drain_chapter_tasks(harness)
    requests = [r for r in harness.client.requests if r.kind is LLMResponseKind.ILLUSTRATION_PROMPT]
    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert gen is not None and gen.calls_reserved == 0
        rev = tx.illustrations.get_settings(harness.book_id, gen.settings_id)
        assert rev is not None
        sizer = harness.runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_CHAPTER)
        assert all(
            0 < sizer.measure(request).size_bytes
            <= (policy.max_request_bytes if request.repair_turns else policy.initial_target_bytes)
            for request in harness.client.requests
        )
        if failure:
            assert gen.state is IllustrationGenerationState.FAILED
            assert gen.reason_code == failure
            if case == "repair_exhausted":
                assert len(requests) == 3 and all(r.repair_turns for r in requests[1:])
            else:
                assert not requests and gen.calls_sent == (3 if case == "unknown" else 2)
            return
        assert gen.state is IllustrationGenerationState.READY, gen.reason_code
        plans = [
            tx.illustrations.list_scopes(
                gen.id, stage=IllustrationScopeStage.CHAPTER, section_id=f"sec-{i}",
            )[0].payload
            for i in range(len(passages))
        ]
    assert all(plan is not None for plan in plans)
    first, second, cat, returned = [plan["moments"][0]["prompt_en"] for plan in plans if plan is not None]
    assert "Subject 1 (woman, adult): Even facial contours, Wide hat. Subject 2 (man, adult): Broad silhouette." in first
    assert "Jagged scar" not in first
    assert "Subject 1 (woman, adult): Even facial contours, checked coat, Jagged scar. Subject 2 (man, adult): Broad silhouette." in second
    assert "No hat" not in second
    assert "Wide hat" not in second
    assert "Small feline silhouette." in cat and "Even facial contours" not in cat and "Jagged scar" not in cat
    assert "Even facial contours, Wide hat, Jagged scar." in returned
    assert "Small feline silhouette" not in returned and "checked coat" not in returned
    candidate_requests = [r for r in harness.client.requests if r.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES]
    assert all(r.contract_version == 2 for r in [*candidate_requests, *requests])
    assert sum(bool(r.repair_turns) for r in candidate_requests) == (case == "participant_repaired")
    first_input = json.loads(requests[0].input_text)
    assert first_input["action_evidence"] == [actions[0]]
    assert first_input["event_ru"] == "Будущий неожиданный поворот"
    assert first_input["scene_location_ru"] == "Зал"
    assert first_input["scene_summary"] == "Сцена в Chapter 0."
    assert first_input["style"] == "monochrome_ink"
    assert [p["source_name"] for p in first_input["participants"].values()] == ["Mara", "Ivo"]
    assert all("Future Observatory" not in r.input_text for r in requests)
    assert len(requests) == 8 and all(r.repair_turns for r in requests[1::2])


async def test_v2_candidates_resolves_registered_person_by_name_when_block_lacks_extract_occurrence(
    tmp_path: Path,
) -> None:
    """When EXTRACT recorded a person in an earlier block but not in the action block, unambiguous canonical/alias lookup <= event_pos resolves without false PARTICIPANT_UNRESOLVED."""
    b0_id = "00000000-0000-4000-8000-000000000100"
    b1_id = "00000000-0000-4000-8000-000000000101"
    p0 = "Mara greeted Ivo at the tall doorway."
    p1 = "Mara crossed the room as Ivo lit the lantern."

    mara_occ = {
        "occurrence_key": canonical_sha((b0_id, 0, 4, "person")),
        "block_id": b0_id, "char_start": 0, "char_end": 4,
    }
    ivo_start = p0.index("Ivo")
    ivo_occ = {
        "occurrence_key": canonical_sha((b0_id, ivo_start, ivo_start + 3, "person")),
        "block_id": b0_id, "char_start": ivo_start, "char_end": ivo_start + 3,
    }
    mara_pos = format_position_key(0, 0, 4)
    ivo_pos = format_position_key(0, 0, ivo_start + 3)

    mara = _entity_item("mara", "Mara")
    mara_payload = {
        **mara.raw_payload(), "schema_version": 2, "occurrences": [mara_occ],
        "mention_count": 1, "first_position_key": mara_pos,
        "forms": [{"form_key": "human", "family": "human", "age_band": "adult",
                   "form_class_en": "woman", "known_at_position_key": mara_pos}],
    }
    ivo = _entity_item("ivo", "Ivo Blackwood")
    ivo_payload = {
        **ivo.raw_payload(), "schema_version": 2, "aliases": ["Ivo"],
        "alias_first_positions": {"Ivo": ivo_pos, "Ivo Blackwood": ivo_pos},
        "first_position_key": ivo_pos, "occurrences": [ivo_occ], "mention_count": 1,
        "forms": [{"form_key": "human", "family": "human", "age_band": "adult",
                   "form_class_en": "man", "known_at_position_key": ivo_pos}],
    }

    def card(owner: str, desc: str, cutoff: str) -> RegistryItem:
        payload = {
            "schema_version": 2, "entity_id": owner, "form_key": "human",
            "family": "human", "age_band": "adult",
            "design_cutoff_position_key": cutoff,
            "visual_anchor_en": f"{desc}.",
            "parts": [{"slots": ["silhouette"], "description_en": desc,
                       "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Допущение"}],
        }
        return RegistryItem(
            generation_id="placeholder", kind=IllustrationRegistryKind.DESIGN,
            item_key=f"card:{owner}:human", entity_id=owner, position_key=cutoff,
            is_back_applicable=False, payload_sha256=canonical_sha(payload), payload=payload,
        )

    def handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            block = data["blocks"][-1]
            quote = block["text"]
            ev = IllustrationCandidateEventV2DTO(
                "ev-1", "Фонарь в комнате", "Мара идёт через комнату, пока Иво зажигает фонарь.",
                "Выразительный кадр.", "action",
                TextEvidenceDTO(block["block_id"], quote, "Ivo lit the lantern", 1),
                (
                    TextEvidenceDTO(block["block_id"], quote, "Mara", 1),
                    TextEvidenceDTO(block["block_id"], quote, "Ivo", 1),
                ),
                (), block["block_id"],
            )
            return parse_payload(
                req.kind,
                json.dumps(asdict(IllustrationCandidatesV2Response(
                    data["scene_id"], (ev,), None, tuple(b["source_unit_id"] for b in data["blocks"]), True,
                ))),
                contract_version=req.contract_version,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return parse_payload(
                req.kind,
                json.dumps(asdict(IllustrationSelectionResponse(
                    (cid,), (IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
                ))),
                contract_version=req.contract_version,
            )
        return parse_payload(
            req.kind,
            json.dumps(asdict(IllustrationPromptV2Response(
                "Subject 1 crosses while Subject 2 lights a lantern",
                "Balanced medium shot", "Quiet room", "Eye-level", "Warm lantern glow",
                caption_en="Mara crosses while Ivo lights a lantern",
            ))),
            contract_version=req.contract_version,
        )

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [(b0_id, p0), (b1_id, p1)])],
        registry_items_spec=[
            replace(mara, payload=mara_payload, payload_sha256=canonical_sha(mara_payload)),
            replace(ivo, payload=ivo_payload, payload_sha256=canonical_sha(ivo_payload)),
            card("mara", "Slender silhouette", mara_pos),
            card("ivo", "Broad silhouette", ivo_pos),
        ],
        handler=handler,
        policy=IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY),
    )
    await _drain_chapter_tasks(harness)
    with harness.uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert gen is not None and gen.state is IllustrationGenerationState.READY, gen.reason_code
        plan = tx.illustrations.list_scopes(
            gen.id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0"
        )[0].payload
    assert plan is not None and len(plan["moments"]) == 1
    assert "Slender silhouette." in plan["moments"][0]["prompt_en"]
    assert "Broad silhouette." in plan["moments"][0]["prompt_en"]


def test_style_profile_directives_color_validation_and_hyphen_cleanup(tmp_path: Path) -> None:
    from linguary.application.illustration_validation import (
        INK_WATERCOLOR_DIRECTIVE,
        monochrome_fact_description,
    )
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.illustrations import (
        ILLUSTRATION_STYLE_INK_WATERCOLOR,
        ILLUSTRATION_STYLE_MONOCHROME_INK,
    )

    assert monochrome_fact_description("emerald-green cloak") == "cloak"
    assert monochrome_fact_description("dark-green wool cloak") == "dark wool cloak"
    assert monochrome_fact_description("bright-green, well-worn coat") == "bright, well-worn coat"
    assert monochrome_fact_description("Red checked coat") == "checked coat"

    extract_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "реальные цвета" in extract_instr
    assert "под одеждой или волосами" in extract_instr
    assert "метафорических" in extract_instr
    design_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.DESIGN]
    assert "monochrome_ink" in design_instr and "ink_watercolor" in design_instr
    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "setting_en" in prompt_instr
    assert "эмоции" in prompt_instr
    assert "monochrome_ink" in prompt_instr and "ink_watercolor" in prompt_instr

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Chapter 1", 0, [("b-0", "Alice opened the painted wooden door.")])],
        registry_items_spec=[],
        handler=lambda _r, _n: (_ for _ in ()).throw(AssertionError("unused")),
        book_id="book-style-val",
    )
    with harness.uow.transaction() as tx:
        snap = harness.source.snapshot(tx, harness.book_id)
    sec0 = harness.document.ordered_sections[0]
    scene_id = snap.entries[0].scenes[0].id
    color_app = IllustrationAppearance(
        entity_id="ent-alice",
        name_ru="Алиса",
        name_en="Alice",
        description_ru="Изумрудно-зелёный плащ",
        description_en="emerald-green travelling cloak",
    )

    wc_prompt = compose_monochrome_prompt(
        "Subject 1 steps through an amber-lit oak doorway.",
        [color_app],
        ILLUSTRATION_STYLE_INK_WATERCOLOR,
        verbatim_appearances=True,
    )
    assert INK_WATERCOLOR_DIRECTIVE in wc_prompt
    assert "emerald-green travelling cloak" in wc_prompt
    assert "amber-lit" in wc_prompt

    wc_moment = ValidatedMoment(
        id="m-wc",
        scene_id=scene_id,
        title_ru="Дверь",
        reason_ru="Причина",
        event_ru="Событие",
        prompt_en=wc_prompt,
        insert_after_block_id="b-0",
        anchors=(SourceAnchor("b-0", 0, 5, "Alice"),),
        character_descriptions=(color_app,),
    )
    validate_moment(
        wc_moment,
        snapshot=snap,
        section=sec0,
        scene_start_block_id="b-0",
        scene_end_block_id="b-0",
        registry={},
        event_position_key=format_position_key(0, 0, 0),
        anchored_appearances=True,
        style_profile=ILLUSTRATION_STYLE_INK_WATERCOLOR,
    )

    # Same color-bearing prompt MUST fail under monochrome_ink (wrong directive and color words).
    with pytest.raises(IllustrationValidationError):
        validate_moment(
            wc_moment,
            snapshot=snap,
            section=sec0,
            scene_start_block_id="b-0",
            scene_end_block_id="b-0",
            registry={},
            event_position_key=format_position_key(0, 0, 0),
            anchored_appearances=True,
            style_profile=ILLUSTRATION_STYLE_MONOCHROME_INK,
        )

    mono_with_color = replace(
        wc_moment,
        prompt_en=(
            "Subject 1 wears an emerald cloak. "
            "Visual details: Subject 1: emerald-green travelling cloak. "
            f"Style: {MONOCHROME_INK_DIRECTIVE}."
        ),
    )
    with pytest.raises(IllustrationValidationError):
        validate_moment(
            mono_with_color,
            snapshot=snap,
            section=sec0,
            scene_start_block_id="b-0",
            scene_end_block_id="b-0",
            registry={},
            event_position_key=format_position_key(0, 0, 0),
            anchored_appearances=True,
            style_profile=ILLUSTRATION_STYLE_MONOCHROME_INK,
        )


async def test_transient_state_change_on_face_surface_accessory_is_scene_scoped(
    tmp_path: Path,
) -> None:
    sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Alice entered weeping with mud on her hands and a lantern.")]),
        ("sec-1", "Chapter 2", 1, [("b-1", "Alice entered the quiet library the next morning.")]),
    ]
    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            *_anchored_character_items(_entity_item("ent-alice", "Alice"), sections),
            _anchored_fact_item(
                _fact_item(
                    "f-perm-face", "ent-alice", section_order=0, char_start=1,
                    temporal_scope="permanent", desc_ru="Высокие скулы", desc_en="Sharp high cheekbones",
                ),
                "face",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-sc-face", "ent-alice", section_order=0, char_start=2,
                    temporal_scope="state_change", desc_ru="Заплаканное лицо", desc_en="Tear-streaked flushed cheeks",
                ),
                "face",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-sc-surface", "ent-alice", section_order=0, char_start=3,
                    temporal_scope="state_change", desc_ru="Руки в грязи", desc_en="Mud-splattered hands",
                ),
                "surface",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-sc-accessory", "ent-alice", section_order=0, char_start=4,
                    temporal_scope="state_change", desc_ru="Фонарь в руке", desc_en="Carrying a brass lantern",
                ),
                "accessory",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-sc-mark", "ent-alice", section_order=0, char_start=5,
                    temporal_scope="state_change", desc_ru="Свежий шрам на виске", desc_en="Fresh scar on temple",
                ),
                "mark",
            ),
        ],
        handler=_fact_test_handler("Alice entered"),
        book_id="book-transient-sc",
    )
    await _drain_chapter_tasks(harness)

    ch1 = _fact_test_moment(harness, "sec-0")
    ch1_fids = set(ch1["character_descriptions"][0]["fact_ids"])
    assert {"f-sc-face", "f-sc-surface", "f-sc-accessory", "f-sc-mark"} <= ch1_fids
    assert "Tear-streaked flushed cheeks" in ch1["prompt_en"]
    assert "Mud-splattered hands" in ch1["prompt_en"]
    assert "Carrying a brass lantern" in ch1["prompt_en"]
    assert "Fresh scar on temple" in ch1["prompt_en"]

    # In Chapter 2, transient state_change on face/surface/accessory must NOT leak across scenes,
    # while permanent face and durable state_change on mark persist.
    ch2 = _fact_test_moment(harness, "sec-1")
    ch2_fids = set(ch2["character_descriptions"][0]["fact_ids"])
    assert "f-sc-face" not in ch2_fids
    assert "f-sc-surface" not in ch2_fids
    assert "f-sc-accessory" not in ch2_fids
    assert "f-perm-face" in ch2_fids
    assert "f-sc-mark" in ch2_fids
    assert "Tear-streaked" not in ch2["prompt_en"]
    assert "Mud-splattered" not in ch2["prompt_en"]
    assert "brass lantern" not in ch2["prompt_en"]
    assert "Sharp high cheekbones" in ch2["prompt_en"]
    assert "Fresh scar on temple" in ch2["prompt_en"]


async def test_monochrome_preserves_design_rewritten_color_only_fact_and_clear_operation(
    tmp_path: Path,
) -> None:
    sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Alice entered the courtyard without her cloak.")]),
    ]
    alice_ent, alice_base_card = _anchored_character_items(
        _entity_item("ent-alice", "Alice"), sections
    )
    card_payload = {
        **alice_base_card.raw_payload(),
        "visual_anchor_en": "Plain silhouette, rich dark hair, wool cloak.",
        "parts": [
            {
                "slots": ["silhouette"],
                "description_en": "Plain silhouette",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Нейтральный силуэт",
            },
            {
                "slots": ["hair"],
                "description_en": "rich dark hair",
                "origin": "source_fact",
                "fact_ids": ["f-color-only"],
                "assumption_ru": None,
            },
            {
                "slots": ["upper"],
                "description_en": "Heavy travelling cloak",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Плащ по умолчанию",
            },
        ],
    }
    alice_card = replace(
        alice_base_card,
        payload=card_payload,
        payload_sha256=canonical_sha(card_payload),
    )

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            alice_ent,
            alice_card,
            _anchored_fact_item(
                _fact_item(
                    "f-color-only", "ent-alice", section_order=0, char_start=1,
                    temporal_scope="permanent", desc_ru="Алый", desc_en="crimson-red",
                ),
                "hair",
            ),
            _anchored_fact_item(
                _fact_item(
                    "f-clear-upper", "ent-alice", section_order=0, char_start=2,
                    temporal_scope="episodic", desc_ru="Без плаща", desc_en="crimson",
                ),
                "upper",
                operation="clear",
            ),
        ],
        handler=_fact_test_handler("Alice entered"),
        book_id="book-color-only-rewrite",
    )
    await _drain_chapter_tasks(harness)

    moment = _fact_test_moment(harness, "sec-0")
    char = moment["character_descriptions"][0]
    assert "f-color-only" in char["fact_ids"]
    assert "rich dark hair" in moment["prompt_en"]
    # `operation="clear"` on `upper` must NOT be dropped even when color stripping empties its text,
    # so the default `Heavy travelling cloak` design assumption is suppressed!
    assert "Heavy travelling cloak" not in moment["prompt_en"]


def test_v2_stage_instructions_hardening_rules_and_book_neutrality() -> None:
    """MR 1: _V2_STAGE_INSTRUCTIONS enforces slot/length/participant/lighting/staging rules and stays book-neutral."""
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS

    extract_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    design_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.DESIGN]
    cand_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.CANDIDATES]
    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]

    assert "0–1 слот" in extract_instr
    assert '["upper", "lower"]' in extract_instr
    assert "temporal_scope" in extract_instr and "permanent" in extract_instr
    assert "episodic" in extract_instr and "state_change" in extract_instr
    assert "description_en" in design_instr and "120" in design_instr
    assert "ragged" in design_instr and "patched" in design_instr and "design_assumption" in design_instr
    assert "местоимения" in cand_instr and "known_characters" in cand_instr
    assert "action.quote" in cand_instr and "action.evidence_text" in cand_instr
    assert "не позже конца action" in cand_instr
    assert "600" in prompt_instr
    assert "local_context_blocks" in prompt_instr
    assert "scene_summary" in prompt_instr
    assert "передний и дальний план" in prompt_instr
    assert "масштаб" in prompt_instr and "реквизит" in prompt_instr
    assert "caption_en" in prompt_instr and "A2" in prompt_instr
    assert "не описывай и не меняй внешность, вид, возраст или одежду участников" in prompt_instr
    assert "lighting_en" in prompt_instr and "темноту" in prompt_instr

    combined = "\n".join(_V2_STAGE_INSTRUCTIONS.values())
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Гарри", "Хогвартс", "Дурсль"):
        assert forbidden not in combined


async def test_v2_prompt_local_context_blocks_and_wire_budget_degradation(
    tmp_path: Path,
) -> None:
    """MR 1: PROMPT v2 passes spoiler-free local_context_blocks and compresses/drops them before ATOMIC_INPUT_TOO_LARGE."""
    # 1. Normal multi-block scene: receives [prev_block, action_block_prefix] without leaking text after action end.
    b0_text = "Every street lamp along the quiet lane went out, leaving the road pitch black."
    b1_text = "Mara sat quietly on the stone wall near the dark hedge. Later, Ivo arrived with a bright torch."
    sections = [("sec-0", "Chapter 1", 0, [("b-0", b0_text), ("b-1", b1_text)])]
    prompt_wire_inputs: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            b1 = next(b for b in data["blocks"] if b["block_id"] == "b-1")
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    b1,
                    event_id="ev-wall",
                    action="Mara sat quietly on the stone wall",
                    participants=("Mara",),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        prompt_wire_inputs.append(data)
        return _chapter_prompt_v2(req, "Subject 1 sits quietly on the stone wall in darkness.")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[*_anchored_character_items(_entity_item("ent-mara", "Mara"), sections)],
        handler=_handler,
        book_id="book-local-ctx",
    )
    await _drain_chapter_tasks(harness)

    assert len(prompt_wire_inputs) == 1
    wire = prompt_wire_inputs[0]
    assert wire["action_evidence"] == ["Mara sat quietly on the stone wall"]
    assert wire["local_context_blocks"] == [
        b0_text,
        "Mara sat quietly on the stone wall",
    ]
    assert "Ivo" not in json.dumps(wire)

    # 2. Long 4,000-char preceding block + tight max_request_bytes where prompt fits without full context
    #    MUST compress/drop local_context_blocks instead of failing with ATOMIC_INPUT_TOO_LARGE!
    huge_prev = ("The dark lane stretched silently under starless clouds. " * 75).strip()
    assert len(huge_prev) > 3500
    sections_tight = [("sec-0", "Chapter 1", 0, [("b-0", huge_prev), ("b-1", b1_text)])]
    tight_wire_inputs: list[dict[str, Any]] = []

    def _tight_handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            b1 = next((b for b in data["blocks"] if b["block_id"] == "b-1"), None)
            if b1 is None:
                return IllustrationCandidatesV2Response(
                    scene_id=data["scene_id"],
                    events=(),
                    zero_reason_ru="Описание улицы.",
                    covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                    complete=True,
                )
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    b1,
                    event_id="ev-wall-tight",
                    action="Mara sat quietly on the stone wall",
                    participants=("Mara",),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        tight_wire_inputs.append(data)
        return _chapter_prompt_v2(req, "Subject 1 sits quietly on the stone wall in darkness.")

    # Measure exact no-context vs full-context PROMPT size to pick a tight ceiling right between them.
    from linguary.application.illustration_context import IllustrationContext

    probe_policy = IllustrationPolicy()
    base_probe = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_PROMPT,
        stage=IllustrationScopeStage.PROMPT,
        input_payload={
            "anchor_quotes": ["Mara sat quietly on the stone wall"],
            "characters": [{"name_en": "Mara", "description_en": "Broad silhouette."}],
            "style": "monochrome_ink",
            "event_ru": "Событие в сцене.",
            "scene_location_ru": "Зал",
            "scene_summary": "Сцена в Chapter 1.",
        },
        book_id="probe",
        conditions_id=None,
        policy=probe_policy,
    )
    assert "local_context_blocks" not in json.loads(base_probe.input_text)
    full_ctx_probe = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_PROMPT,
        stage=IllustrationScopeStage.PROMPT,
        input_payload={
            "anchor_quotes": ["Mara sat quietly on the stone wall"],
            "characters": [{"name_en": "Mara", "description_en": "Broad silhouette."}],
            "style": "monochrome_ink",
            "event_ru": "Событие в сцене.",
            "scene_location_ru": "Зал",
            "scene_summary": "Сцена в Chapter 1.",
            "local_context_blocks": ["..." + huge_prev[-697:], "Mara sat quietly on the stone wall"],
        },
        book_id="probe",
        conditions_id=None,
        policy=probe_policy,
    )
    assert len(json.loads(full_ctx_probe.input_text)["local_context_blocks"]) == 2
    with harness.uow.read_transaction() as tx:
        gen0 = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert gen0 is not None
        rev0 = tx.illustrations.get_settings(harness.book_id, gen0.settings_id)
        assert rev0 is not None
        probe_sizer = harness.runtime.sizer_for(rev0, LLMCallStage.ILLUSTRATION_CHAPTER)
    no_ctx_bytes = probe_sizer.measure(base_probe).size_bytes
    full_ctx_bytes = probe_sizer.measure(full_ctx_probe).size_bytes
    assert full_ctx_bytes > no_ctx_bytes + 400
    padded_desc = "Finely crosshatched ink outline with subtle tonal shading. " * 20
    mara_ent, mara_card = _anchored_character_items(_entity_item("ent-mara", "Mara"), sections_tight)
    padded_card_payload = {
        **mara_card.raw_payload(),
        "visual_anchor_en": padded_desc.strip(),
        "parts": [
            {
                "slots": ["silhouette"],
                "description_en": padded_desc.strip(),
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": "Допущение",
            }
        ],
    }
    padded_card = replace(
        mara_card,
        payload=padded_card_payload,
        payload_sha256=canonical_sha(padded_card_payload),
    )
    padded_no_ctx = probe_sizer.measure(
        IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_PROMPT,
            stage=IllustrationScopeStage.PROMPT,
            input_payload={
                "anchor_quotes": ["Mara sat quietly on the stone wall"],
                "characters": [
                    {
                        "name_en": "Mara",
                        "caption_name": "Mara",
                        "description_en": padded_desc.strip(),
                    }
                ],
                "style": "monochrome_ink",
                "event_ru": "Событие в сцене.",
                "scene_location_ru": "Зал",
                "scene_summary": "Сцена в Chapter 1.",
            },
            book_id="probe",
            conditions_id=None,
            policy=probe_policy,
        )
    ).size_bytes
    # Budget fits without local_context_blocks, but NOT even with the smallest local_context_blocks tier -> omits context cleanly!
    tight_policy = IllustrationPolicy(max_request_bytes=padded_no_ctx + 1200 + 20)

    harness_tight = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections_tight,
        registry_items_spec=[mara_ent, padded_card],
        handler=_tight_handler,
        policy=tight_policy,
        book_id="book-local-ctx-tight",
    )
    await _drain_chapter_tasks(harness_tight)

    with harness_tight.uow.read_transaction() as tx:
        gen_tight = tx.illustrations.get_generation(harness_tight.book_id, harness_tight.generation_id)
        assert gen_tight is not None
        assert gen_tight.state is IllustrationGenerationState.READY, gen_tight.reason_code
        rev_tight = tx.illustrations.get_settings(harness_tight.book_id, gen_tight.settings_id)
        assert rev_tight is not None
        tight_sizer = harness_tight.runtime.sizer_for(rev_tight, LLMCallStage.ILLUSTRATION_CHAPTER)

    prompt_reqs = [r for r in harness_tight.client.requests if r.kind is LLMResponseKind.ILLUSTRATION_PROMPT]
    assert len(prompt_reqs) == 1
    assert tight_sizer.measure(prompt_reqs[0]).size_bytes <= tight_policy.initial_target_bytes
    # Full/compressed local_context_blocks did not fit -> omitted cleanly without ATOMIC_INPUT_TOO_LARGE!
    assert len(tight_wire_inputs) == 1
    assert "local_context_blocks" not in tight_wire_inputs[0]


def test_speech_bubble_predicates_after_negative_lists_remain_disallowed() -> None:
    from linguary.application.illustration_validation import find_speech_bubble_term

    for composition in (
        "No logos, empty courtyard, shadowed stone arches, speech bubbles float over the gate.",
        "No logos, empty courtyard, shadowed stone arches, speech bubbles are floating over the gate.",
        "No lettering, clean stone corridor, arch featuring speech bubbles.",
        "No lettering, clean stone corridor, arch featuring bright speech bubbles.",
    ):
        assert find_speech_bubble_term(composition) == "speech bubbles", composition

    for composition in (
        "No logos, captions, or speech bubbles appear.",
        "No lettering, hanging banners, or speech bubbles.",
        "No hanging speech bubbles.",
        "Without brightly painted signs, hovering drones, speech bubbles.",
    ):
        assert find_speech_bubble_term(composition) is None, composition


def test_dynamic_wear_distinguishes_clothing_from_expressions_and_phrasal_verbs() -> None:
    from linguary.application.illustration_chapter import find_disallowed_appearance_in_composition

    for composition, expected in (
        ("Subject 2 wears a calm expression and a heavy coat.", "wears"),
        ("Both subjects wear thin scarves.", "wear"),
        ("Subject 2 wears on her head a broad-brimmed hat.", "wears"),
        ("Subject 2 wears on her wrists a pair of silk gloves.", "wears"),
        ("Subject 2 wears on her head a crown.", "wears"),
        ("Subject 2 wears on her neck a silver necklace.", "wears"),
        ("The lining wears thin where boots rub.", None),
        ("The patches wear thin because uniforms rub.", None),
        ("The fabric wears thin from boots.", None),
        ("Subject 2 wears a calm expression and nods.", None),
        ("The marks are wearing off slowly.", None),
        ("The excitement wears off almost immediately.", None),
        ("The fabric wears away unevenly.", None),
        ("The evening wears on well past midnight.", None),
        ("Subject 2 wears a calm expression and pulls off boots.", None),
        ("Subject 2 wears off-white boots.", "wears"),
        ("Subject 2 wears off white boots.", "wears"),
        ("Subject 2 wears lovely boots.", "wears"),
        ("Subject 2 wears thin lovely boots.", "wears"),
    ):
        assert find_disallowed_appearance_in_composition(composition) == expected, composition


def test_mr1a_speech_bubble_negation_dynamic_eyes_and_per_field_prompt_diagnostics() -> None:
    """MR 1A.2: speech bubble negation window, dynamic eye expressions, and per-field PROMPT v2 diagnostics."""
    from linguary.application.illustration_chapter import find_disallowed_appearance_in_composition
    from linguary.application.illustration_validation import find_speech_bubble_term
    from linguary.domain.illustrations import (
        ILLUSTRATION_STYLE_INK_WATERCOLOR,
        IllustrationScope,
        IllustrationSettingsRevision,
    )

    # 1. Direct negations and negative enumerations are allowed.
    for allowed in (
        "Clean ink scene, no speech bubbles.",
        "Pure illustration without any speech bubbles or text boxes.",
        "Detailed stone hall, free of comic captions.",
        "Never add thought bubbles or text-boxes.",
        "Avoid speech balloons.",
        "Zero text boxes in the corner.",
        "Neither speech bubbles nor thought bubbles appear.",
        "Frame the scene, free of any decorative edges, captions, text, watermarks, or speech bubbles.",
        "Free of decorative frames, captions, text, watermarks, or speech bubbles.",
        "No text, watermarks, captions, speech bubbles.",
        "No decorative frames, captions, text, watermarks, or speech bubbles.",
        "Neither captions nor visible full-width outlined overhead comic speech bubbles.",
        "Without a speech bubble.",
        "Avoid a speech bubble.",
        "Never draw a speech bubble.",
    ):
        assert find_speech_bubble_term(allowed) is None, allowed

    # Positive depictions remain forbidden after a clause boundary or an unrelated negation.
    for forbidden in (
        "No dialogue, tall stone arches surround a bright speech bubble.",
        "No signs, and a speech bubble floats above.",
        "No signs, tall arches frame cloud or speech bubble",
        "No signs, a speech bubble floats above.",
        "No decorative lettering anywhere above the bright wide speech bubble.",
        "Without text, a speech bubble floats above.",
        "Without an extremely large ornate speech bubble.",
    ):
        assert find_speech_bubble_term(forbidden) == "speech bubble", forbidden

    assert find_speech_bubble_term("No dialogue. A speech bubble floats above.") == "speech bubble"
    assert find_speech_bubble_term("No labels; thought bubble hovers.") == "thought bubble"
    assert find_speech_bubble_term("No signs:\nA comic caption sits below.") == "comic caption"
    assert (
        find_speech_bubble_term(
            "No dialogue, tall dark stone arches frame a floating bright speech bubble."
        )
        == "speech bubble"
    )

    # 2. Verb "eyed", "wide-eyed", and dynamic eye expressions are allowed; color/anatomical composites rejected.
    for allowed_comp in (
        "Subject 1 eyed the envelope warily.",
        "Subject 1 stares wide-eyed at the doorway.",
        "Subject 1 recoils with wide eyes.",
        "Subject 1 peers forward with squinted eyes.",
        "Subject 1 flinches with squeezed-shut eyes.",
        "Subject 1 looks back with frightened eyes.",
        "Subject 1 pauses with tearful eyes and shut eyes.",
        "Subject 1 glares with narrowed eyes.",
    ):
        assert find_disallowed_appearance_in_composition(allowed_comp) is None, allowed_comp

    assert find_disallowed_appearance_in_composition("A green-eyed figure steps in.") == "green-eyed"
    assert find_disallowed_appearance_in_composition("A beetle-eyed figure glares.") == "beetle-eyed"
    assert find_disallowed_appearance_in_composition("A golden-eyed watcher waits.") == "golden-eyed"
    assert find_disallowed_appearance_in_composition("Subject 1 looks with bright green eyes.") == "with bright green eyes"
    for allowed_comp in (
        "while Subject 2 wears a calm, resolute expression.",
        "Both subjects wear calm, resolute expressions.",
        "wearing a tight-lipped smile",
        "wearing a calm and resolute grin",
        "The excitement wears off.",
        "Her patience is wearing thin.",
        "As the hours wear on, the door creaks.",
        "The marks wear away.",
        "Patience wears thin as the coats pile up.",
    ):
        assert find_disallowed_appearance_in_composition(allowed_comp) is None, allowed_comp

    for forbidden, wear in (
        ("Subject 1 is wearing a coat.", "wearing"),
        ("Subject 2 wears a travelling cloak.", "wears"),
        ("Both subjects wear dark cloaks and calm expressions.", "wear"),
        ("Both subjects wear school uniforms and eager expressions.", "wear"),
        ("Subject 2 wears a wool gown and pale expression.", "wears"),
        ("Subject 2 wears a white dress and pale expression.", "wears"),
        ("Both subjects wear thin wool cloaks.", "wear"),
        ("Subject 2 wears a jacket with a pale expression.", "wears"),
        ("Subject 2 wears her the pale expression.", "wears"),
    ):
        assert find_disallowed_appearance_in_composition(forbidden) == wear, forbidden

    # 3. Per-field diagnostics in _validate_render_response v2 PROMPT + caption_en checks.
    chapter = IllustrationChapter.__new__(IllustrationChapter)
    now = datetime(2026, 12, 28, tzinfo=UTC)
    scope = IllustrationScope(
        id="sc-p-diag",
        generation_id="gen-diag",
        parent_scope_id=None,
        stage=IllustrationScopeStage.PROMPT,
        scope_key="prompt:sec-0:c1",
        section_id="sec-0",
        section_order=0,
        section_title="Ch 1",
        input_sha256="a" * 64,
        state=IllustrationScopeState.RUNNING,
        task_id=None,
        reason_code=None,
        attempt_id=None,
        output_sha256=None,
        payload=None,
        summary={"moment_id": "m1", "characters": []},
        created_at=now,
        updated_at=now,
    )
    rev_mono = IllustrationSettingsRevision(
        id="rev-mono",
        book_id="book-diag",
        revision=1,
        settings_sha256="b" * 64,
        settings=IllustrationSettings(enabled=True, model_reference="m", model_prompts="m"),
        created_at=now,
    )
    rev_wc = replace(
        rev_mono,
        id="rev-wc",
        settings=replace(rev_mono.settings, style=ILLUSTRATION_STYLE_INK_WATERCOLOR),
    )

    def _make(**overrides: str) -> IllustrationPromptV2Response:
        base = {
            "action_en": "A figure eyed the doorway with wide eyes",
            "staging_en": "Centered in the foreground without any speech bubbles",
            "setting_en": "Stone corridor with arched ceiling",
            "camera_en": "Medium eye-level shot",
            "lighting_en": "Dim lantern glow",
            "caption_en": "A figure looks at the stone doorway",
        }
        base.update(overrides)
        return IllustrationPromptV2Response(**base)

    # Valid composition using "eyed", "with wide eyes", and negated "without any speech bubbles".
    ok = chapter._validate_render_response(scope, _make(), rev_mono)
    assert ok.ok and ok.payload is not None
    assert ok.payload["caption_en"] == "A figure looks at the stone doorway"

    # Each of the 5 checks reports the exact field name and matched token/rule.
    r_empty = chapter._validate_render_response(scope, _make(camera_en="   "), rev_mono)
    assert not r_empty.ok and "camera_en" in r_empty.repair_reason
    r_cyr = chapter._validate_render_response(scope, _make(setting_en="Каменный зал"), rev_mono)
    assert not r_cyr.ok and "setting_en" in r_cyr.repair_reason and "кириллица" in r_cyr.repair_reason
    r_bub = chapter._validate_render_response(scope, _make(staging_en="A thought bubble floats"), rev_mono)
    assert not r_bub.ok and "staging_en" in r_bub.repair_reason and "thought bubble" in r_bub.repair_reason
    r_col = chapter._validate_render_response(scope, _make(lighting_en="Warm amber glow"), rev_mono)
    assert not r_col.ok and "lighting_en" in r_col.repair_reason and "amber" in r_col.repair_reason
    assert chapter._validate_render_response(scope, _make(lighting_en="Warm amber glow"), rev_wc).ok
    r_app = chapter._validate_render_response(scope, _make(action_en="A figure wearing a heavy coat"), rev_mono)
    assert not r_app.ok and "action_en" in r_app.repair_reason and "wearing" in r_app.repair_reason

    # caption_en validation rules: non-empty, no Cyrillic, <= 90, no trailing period.
    for bad_cap, expected_tok in (
        ("   ", "caption_en"),
        ("Фигура у двери", "кириллица"),
        ("a" * 91, "90"),
        ("A figure waits at the doorway.", "точкой"),
    ):
        r_cap = chapter._validate_render_response(scope, _make(caption_en=bad_cap), rev_mono)
        assert not r_cap.ok and "caption_en" in r_cap.repair_reason and expected_tok in r_cap.repair_reason


async def test_mr1a_caption_en_persisted_end_to_end_and_backward_compatible(tmp_path: Path) -> None:
    """MR 1A.4: caption_en survives validate_moment -> CHAPTER scope -> IllustrationView, while legacy moments decode as ''."""
    from linguary.application.illustration_view import build_illustration_view

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req, _chapter_event_v2(data["blocks"][0], action="Alice opened the door"))
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Яркий кадр"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return _chapter_prompt_v2(
                req,
                "A figure opens the heavy door with wide eyes",
                caption_en="Alice opens the heavy oak door",
            )
        raise AssertionError(req.kind)

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=[("sec-0", "Ch 1", 0, [("b-0", "Alice opened the door into the dark hall.")])],
        registry_items_spec=[],
        handler=_handler,
        book_id="book-caption-e2e",
    )
    await _drain_chapter_tasks(harness)

    moment = _fact_test_moment(harness, "sec-0")
    assert moment["caption_en"] == "Alice opens the heavy oak door"

    # ValidatedMoment round-trip preserves caption_en and accepts legacy dicts without caption_en.
    vm = ValidatedMoment.from_dict(moment)
    assert vm.caption_en == "Alice opens the heavy oak door"
    assert vm.to_dict()["caption_en"] == "Alice opens the heavy oak door"
    legacy_dict = {k: v for k, v in moment.items() if k != "caption_en"}
    vm_legacy = ValidatedMoment.from_dict(legacy_dict)
    assert vm_legacy.caption_en == ""
    assert "caption_en" not in vm_legacy.to_dict()

    # IllustrationView decodes caption_en from accepted CHAPTER scope.
    view = build_illustration_view(harness.uow, harness.book_id, section_id="sec-0")
    assert view.selected_chapter is not None
    assert view.selected_chapter.moments[0].caption_en == "Alice opens the heavy oak door"


async def test_mr3_adjacent_scenes_two_characters_clothing_lifecycle_and_isolation(
    tmp_path: Path,
) -> None:
    """MR 3: two characters across 4 adjacent scenes verify (a) before putting on, (b) putting on,
    (c) next scene persistence for confirmed state_change vs expiry for episodic and legacy unconfirmed,
    (d) after replacement/removal, plus empty clothing slots and strict per-subject isolation in prompt_en."""
    sections = [
        ("sec-0", "Scene 1: Departure", 0, [("b-0", "Leo and Maya waited on the misty station platform.")]),
        ("sec-1", "Scene 2: Putting On", 1, [("b-1", "Leo pulled on a black school robe and heavy boots while Maya wore striped pyjamas.")]),
        ("sec-2", "Scene 3: Next Scene", 2, [("b-2", "Leo and Maya stepped into the vaulted stone hall together.")]),
        ("sec-3", "Scene 4: Removal & Replacement", 3, [("b-3", "Leo switched to a grey travelling coat without boots while Maya waved.")]),
    ]

    # Seed Leo with an ALREADY ACCEPTED legacy card containing invented upper+lower and footwear assumptions
    # plus a permanent accessory; seed Maya with silhouette + permanent hair and NO clothing facts.
    leo_ent, leo_base_card = _anchored_character_items(
        _entity_item("ent-leo", "Leo"), sections, appearance_en="Slender boy silhouette"
    )
    leo_card_payload = {
        **leo_base_card.raw_payload(),
        "visual_anchor_en": "Slender boy silhouette, Plain dark tunic, Worn brown shoes, Round glasses.",
        "parts": [
            {
                "slots": ["silhouette"], "description_en": "Slender boy silhouette",
                "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт мальчика",
            },
            {
                "slots": ["upper", "lower"], "description_en": "Plain dark tunic",
                "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Выдуманная одежда",
            },
            {
                "slots": ["footwear"], "description_en": "Worn brown shoes",
                "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Выдуманная обувь",
            },
            {
                "slots": ["accessory"], "description_en": "Round glasses",
                "origin": "source_fact", "fact_ids": ["f-leo-glasses"], "assumption_ru": None,
            },
        ],
    }
    leo_card = replace(leo_base_card, payload=leo_card_payload, payload_sha256=canonical_sha(leo_card_payload))
    maya_ent, maya_card = _anchored_character_items(
        _entity_item("ent-maya", "Maya"), sections, appearance_en="Tall girl silhouette"
    )

    def _v2_fact(
        fid: str, eid: str, sec: int, char: int, scope: str, slots: list[str], desc_en: str,
        *, operation: str = "set", extract_rules_version: int | None = 2,
    ) -> RegistryItem:
        base = _fact_item(fid, eid, section_order=sec, char_start=char, temporal_scope=scope, desc_ru="Деталь", desc_en=desc_en)
        pay = {
            **base.raw_payload(), "schema_version": 2, "slots": slots, "operation": operation,
            "known_at_position_key": base.position_key, "form_key": "human",
        }
        if extract_rules_version is not None:
            pay["extract_rules_version"] = extract_rules_version
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(blk, action=blk["text"], participants=("Leo", "Maya")),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        return _chapter_prompt_v2(
            req,
            "Subject 1 and Subject 2 stand side by side",
            caption_en="Two young travellers stand together",
        )

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            leo_ent, leo_card, maya_ent, maya_card,
            _v2_fact("f-leo-glasses", "ent-leo", 0, 1, "permanent", ["accessory"], "Round glasses"),
            _v2_fact("f-maya-hair", "ent-maya", 0, 1, "permanent", ["hair"], "Long dark braid"),
            # Scene 1: Leo puts on confirmed long-term school robe + boots (extract_rules_version=2);
            # Maya has episodic pyjamas AND legacy unconfirmed state_change cape (no extract_rules_version)!
            _v2_fact("f-leo-robe", "ent-leo", 1, 1, "state_change", ["upper", "lower"], "Black school robe", extract_rules_version=2),
            _v2_fact("f-leo-boots", "ent-leo", 1, 2, "state_change", ["footwear"], "Heavy leather boots", extract_rules_version=2),
            _v2_fact("f-maya-pyjamas", "ent-maya", 1, 1, "episodic", ["upper", "lower"], "Striped nightgown", extract_rules_version=2),
            _v2_fact("f-maya-legacy-hat", "ent-maya", 1, 2, "state_change", ["headwear"], "Legacy wool hood", extract_rules_version=None),
            # Scene 3: Leo replaces school robe with travelling coat and removes boots (confirmed state_change).
            _v2_fact("f-leo-coat", "ent-leo", 3, 1, "state_change", ["upper"], "Grey travelling coat", extract_rules_version=2),
            _v2_fact("f-leo-boots-off", "ent-leo", 3, 2, "state_change", ["footwear"], "", operation="clear", extract_rules_version=2),
        ],
        handler=_handler,
        book_id="book-mr3-4moments",
    )
    await _drain_chapter_tasks(harness)

    # (a) Before putting clothing on (sec-0): legacy invented tunic/shoes excluded, confirmed traits kept, Maya has empty clothing slot!
    m0 = _fact_test_moment(harness, "sec-0")
    assert "Subject 1 (human, adult): Slender boy silhouette, Round glasses. Subject 2 (human, adult): Tall girl silhouette, Long dark braid." in m0["prompt_en"]
    assert "Plain dark tunic" not in m0["prompt_en"]
    assert "Worn brown shoes" not in m0["prompt_en"]
    assert "Black school robe" not in m0["prompt_en"]
    assert "Выдуманная одежда" not in m0["assumptions_ru"]
    assert "Выдуманная обувь" not in m0["assumptions_ru"]

    # (b) In the putting-on scene (sec-1): Leo gets confirmed robe + boots; Maya gets episodic nightgown + legacy hood (same scene).
    m1 = _fact_test_moment(harness, "sec-1")
    assert "Subject 1 (human, adult): Slender boy silhouette, Black school robe, Heavy leather boots, Round glasses." in m1["prompt_en"]
    assert "Subject 2 (human, adult): Tall girl silhouette, Long dark braid, Striped nightgown, Legacy wool hood." in m1["prompt_en"]

    # (c) In the NEXT scene (sec-2): Leo's confirmed state_change robe + boots PERSIST;
    # Maya's episodic nightgown AND legacy unconfirmed hood DISAPPEAR, leaving an empty clothing slot with zero bleed from Leo!
    m2 = _fact_test_moment(harness, "sec-2")
    assert "Subject 1 (human, adult): Slender boy silhouette, Black school robe, Heavy leather boots, Round glasses." in m2["prompt_en"]
    assert "Subject 2 (human, adult): Tall girl silhouette, Long dark braid." in m2["prompt_en"]
    assert "Striped nightgown" not in m2["prompt_en"]
    assert "Legacy wool hood" not in m2["prompt_en"]
    # Verify per-subject isolation in character_descriptions too.
    m2_by_id = {c["entity_id"]: c for c in m2["character_descriptions"]}
    assert "Black school robe" in m2_by_id["ent-leo"]["description_en"]
    assert "Black school robe" not in m2_by_id["ent-maya"]["description_en"]
    assert "Heavy leather boots" not in m2_by_id["ent-maya"]["description_en"]

    # (d) After replacement & removal (sec-3): Leo's robe is atomically replaced by coat and boots are removed!
    m3 = _fact_test_moment(harness, "sec-3")
    assert "Subject 1 (human, adult): Slender boy silhouette, Grey travelling coat, Round glasses." in m3["prompt_en"]
    assert "Black school robe" not in m3["prompt_en"]
    assert "Heavy leather boots" not in m3["prompt_en"]
    assert "Subject 2 (human, adult): Tall girl silhouette, Long dark braid." in m3["prompt_en"]


async def test_mr3_accepted_card_keeps_confirmed_clothing_drops_invented_and_rebuilds_stale_chapter_cache(
    tmp_path: Path,
) -> None:
    """MR 3: accepted card preserves confirmed source_fact clothing while dropping invented basic clothing,
    invalidates stale CHAPTER cache with invented clothing parts, and reuses clean PROMPT on warm run."""
    from sqlalchemy import update
    from linguary.adapters.db.illustration_models import IllustrationScopeRow
    from linguary.application.illustrations import revoke_active_in_transaction
    from linguary.domain.book_conditions import thaw

    sections = [("sec-0", "Chapter 1", 0, [("b-0", "Mara stepped into the quiet archway.")])]
    mara_ent, mara_base_card = _anchored_character_items(
        _entity_item("ent-mara", "Mara"), sections, appearance_en="Tall upright posture"
    )
    mara_card_payload = {
        **mara_base_card.raw_payload(),
        "visual_anchor_en": "Tall upright posture, Tight dark bun, Wool travelling cloak, Plain dark skirt, Worn leather boots.",
        "parts": [
            {"slots": ["silhouette"], "description_en": "Tall upright posture", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт"},
            {"slots": ["hair"], "description_en": "Tight dark bun", "origin": "source_fact", "fact_ids": ["f-bun"], "assumption_ru": None},
            {"slots": ["upper"], "description_en": "Wool travelling cloak", "origin": "source_fact", "fact_ids": ["f-cloak"], "assumption_ru": None},
            {"slots": ["lower"], "description_en": "Plain dark skirt", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Выдуманная юбка"},
            {"slots": ["footwear"], "description_en": "Worn leather boots", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Выдуманная обувь"},
        ],
    }
    mara_card = replace(mara_base_card, payload=mara_card_payload, payload_sha256=canonical_sha(mara_card_payload))

    prompt_calls = 0

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(req, _chapter_event_v2(data["blocks"][0], action="Mara stepped", participants=("Mara",)))
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        prompt_calls += 1
        return _chapter_prompt_v2(req, "Subject 1 steps into the stone archway", caption_en="Mara enters the stone archway")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            mara_ent, mara_card,
            _anchored_fact_item(_fact_item("f-bun", "ent-mara", section_order=0, char_start=1, temporal_scope="permanent", desc_ru="Пучок", desc_en="Tight dark bun"), "hair"),
            _anchored_fact_item(_fact_item("f-cloak", "ent-mara", section_order=0, char_start=2, temporal_scope="permanent", desc_ru="Плащ", desc_en="Wool travelling cloak"), "upper"),
        ],
        handler=_handler,
        book_id="book-mr3-card-cache",
    )
    await _drain_chapter_tasks(harness)
    assert prompt_calls == 1

    m0 = _fact_test_moment(harness, "sec-0")
    assert "Subject 1 (human, adult): Tall upright posture, Tight dark bun, Wool travelling cloak." in m0["prompt_en"]
    assert "Plain dark skirt" not in m0["prompt_en"]
    assert "Worn leather boots" not in m0["prompt_en"]
    assert "Выдуманная юбка" not in m0["assumptions_ru"]
    assert "Выдуманная обувь" not in m0["assumptions_ru"]

    # Simulate a stale pre-MR3 cached CHAPTER scope that still contained an invented lower design_assumption in parts.
    with harness.uow.read_transaction() as tx:
        ch_scope = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0")[0]
        reg_items, _ = tx.illustrations.query_registry_items(harness.generation_id)
        gen1 = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert ch_scope.payload is not None and gen1 is not None and gen1.registry_sha256 is not None
        stale_ch_payload = thaw(ch_scope.payload)
        stale_ch_payload["moments"][0]["character_descriptions"][0]["parts"].append({
            "slots": ["lower"], "description_en": "Plain dark skirt", "origin": "design_assumption",
            "fact_ids": [], "assumption_ru": "Выдуманная юбка", "sources": [],
        })
        stale_ch_payload["moments"][0]["prompt_en"] += " Plain dark skirt."
    with harness.uow._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == ch_scope.id)
            .values(payload_json=stale_ch_payload)
        )
        session.commit()

    # Gen 2 with the exact same registry_sha256 MUST reject stale CHAPTER cache, rebuild clean projection,
    # and REUSE the clean PROMPT scope (0 extra PROMPT LLM calls)!
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="force_new")
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id, settings_id=head.settings_id, request_key="req-mr3-ch-rebuild",
            source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        tx.illustrations.upsert_registry_items(gen2.id, [replace(item, generation_id=gen2.id) for item in reg_items])
        gen2 = tx.illustrations.seal_registry(harness.book_id, gen2.id, registry_sha256=gen1.registry_sha256)
        gen2 = tx.illustrations.update_generation_state(harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None)
        harness.generation_id = gen2.id
        harness.chapter.plan_chapter_scopes(tx, gen2, snap)
    await _drain_chapter_tasks(harness)

    assert prompt_calls == 1  # clean PROMPT reused by fingerprint!
    rebuilt = _fact_test_moment(harness, "sec-0")
    assert "Plain dark skirt" not in rebuilt["prompt_en"]
    assert "Wool travelling cloak" in rebuilt["prompt_en"]

    # Pre-MR3 PROMPT whose characters[].description_en included invented skirt produces a different input_sha256.
    with harness.uow.read_transaction() as tx:
        p_scope = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-0")[0]
        p_req = thaw(p_scope.summary["request_input"])
        old_p_req = {
            **p_req,
            "characters": [
                {
                    **p_req["characters"][0],
                    "description_en": "Tall upright posture, Tight dark bun, Wool travelling cloak, Plain dark skirt.",
                }
            ],
        }
        assert canonical_sha(old_p_req) != canonical_sha(p_req)
        assert p_scope.summary.get("reused_from_scope_id") is not None


def test_mr3_composition_blocks_free_clothing_leak_and_prompts_enforce_mr3_rules() -> None:
    """MR 3: free clothing descriptions leaking onto another subject are blocked, putting-on actions pass, and V2 prompts stay book-neutral."""
    from linguary.application.illustration_chapter import (
        _can_reuse_render_scope_payload,
        find_disallowed_appearance_in_composition,
    )
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.illustrations import IllustrationScope

    for bad_comp in (
        "Subject 2 in black robes sits opposite Subject 1.",
        "Subject 2, in a black school robe, watches silently.",
        "Subject 1 and Subject 2 in school robes lean forward.",
        "Both subjects in matching robes look at the door.",
        "Subject 2 clad in dark wool stands beside the bench.",
        "Subject 2 is dressed in a uniform.",
        "Subject 2 wears a travelling cloak.",
    ):
        assert find_disallowed_appearance_in_composition(bad_comp) is not None, bad_comp

    for allowed_comp in (
        "Subject 1 pulls on a heavy cloak while Subject 2 watches from the bench.",
        "Subject 1 takes off a wool cloak near the doorway.",
        "Subject 1 in the compartment holds a folded cloak.",
        "Subject 1 hangs a cloak on the wooden peg beside Subject 2.",
        "Subject 1 and Subject 2 sit opposite each other in the dim train compartment.",
    ):
        assert find_disallowed_appearance_in_composition(allowed_comp) is None, allowed_comp

    now = datetime(2026, 12, 29, tzinfo=UTC)
    policy = IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY)
    leaked_prompt_scope = IllustrationScope(
        id="sc-p-leak", generation_id="g1", parent_scope_id=None,
        stage=IllustrationScopeStage.PROMPT, scope_key="prompt:sec-0:ev1",
        section_id="sec-0", section_order=0, section_title="Ch 1",
        input_sha256="a" * 64, state=IllustrationScopeState.ACCEPTED,
        task_id=None, reason_code=None, attempt_id=None, output_sha256="b" * 64,
        payload={"schema_version": 2, "scene_composition_en": "Subject 2 in black robes watches Subject 1."},
        summary={}, created_at=now, updated_at=now,
    )
    clean_prompt_scope = replace(
        leaked_prompt_scope,
        id="sc-p-clean",
        payload={"schema_version": 2, "scene_composition_en": "Subject 2 watches Subject 1 across the table."},
    )
    assert not _can_reuse_render_scope_payload(IllustrationScopeStage.PROMPT, policy, leaked_prompt_scope)
    assert _can_reuse_render_scope_payload(IllustrationScopeStage.PROMPT, policy, clean_prompt_scope)

    extract_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    design_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.DESIGN]
    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "state_change" in extract_instr and "episodic" in extract_instr and "пижама" in extract_instr
    assert "upper, lower, footwear" in design_instr and "source_fact" in design_instr
    assert "не переноси костюм другого участника" in prompt_instr
    combined = "\n".join(_V2_STAGE_INSTRUCTIONS.values())
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Гарри", "Хогвартс", "Дурсль"):
        assert forbidden not in combined


@pytest.mark.parametrize("style", ["monochrome_ink", "ink_watercolor"])
async def test_mr9a_clear_suppresses_text_both_palettes_preserves_independent_lower_and_handles_only_slot(
    tmp_path: Path, style: str,
) -> None:
    """MR 9A: clear closes earlier values/assumptions without emitting clear text in both palettes, preserves
    independent lower, treats composite clothing atomically, defaults missing operation to set, restores on
    later set, and falls back to shortlist or fails appearance_unresolved when the only slot is cleared."""
    sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Alice took off her cloak beside the hearth.")]),
        ("sec-1", "Chapter 2", 1, [("b-1", "Alice shed her robe near the archway.")]),
        ("sec-2", "Chapter 3", 2, [("b-2", "Alice put on a dark wool coat in the courtyard.")]),
    ]
    alice_ent, alice_card = _anchored_character_items(
        _entity_item("ent-alice", "Alice"), sections, appearance_en="Slender upright frame",
    )

    def _fact_with(
        fid: str, sec: int, char: int, slots: list[str], desc_en: str,
        *, scope: str = "state_change", operation: str | None = "set",
    ) -> RegistryItem:
        base = _fact_item(fid, "ent-alice", section_order=sec, char_start=char, temporal_scope=scope, desc_ru="Деталь", desc_en=desc_en)
        pay: dict[str, Any] = {
            **base.raw_payload(), "schema_version": 2, "slots": slots,
            "known_at_position_key": base.position_key, "form_key": "human",
            "extract_rules_version": 2,
        }
        if operation is not None:
            pay["operation"] = operation
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            alice_ent, alice_card,
            # Legacy fact WITHOUT explicit "operation" key must default to "set".
            _fact_with("f-legacy-hair", 0, 1, ["hair"], "Neat auburn braid", scope="permanent", operation=None),
            _fact_with("f-upper-1", 0, 2, ["upper"], "Crimson wool cloak", scope="state_change", operation="set"),
            _fact_with("f-lower-1", 0, 3, ["lower"], "Navy wool trousers", scope="state_change", operation="set"),
            _fact_with("f-clear-upper-1", 0, 4, ["upper"], "Removed crimson cloak", scope="state_change", operation="clear"),
            # Chapter 2: composite ("upper", "lower") then clear upper -> composite removed atomically, no clear text!
            _fact_with("f-robe-2", 1, 1, ["upper", "lower"], "Long emerald velvet robe", scope="state_change", operation="set"),
            _fact_with("f-clear-upper-2", 1, 2, ["upper"], "No upper garment", scope="state_change", operation="clear"),
            # Chapter 3: later set upper restores upper cleanly.
            _fact_with("f-coat-3", 2, 1, ["upper"], "Dark travelling coat", scope="state_change", operation="set"),
        ],
        handler=_fact_test_handler("Alice"),
        style=style,
        book_id=f"book-mr9a-clear-{style}",
    )
    await _drain_chapter_tasks(harness)

    # Chapter 1: legacy hair renders, clear upper suppresses cloak + emits NO clear text, independent lower survives!
    m0 = _fact_test_moment(harness, "sec-0")
    char0 = m0["character_descriptions"][0]
    assert "Removed" not in m0["prompt_en"]
    assert "cloak" not in m0["prompt_en"].lower()
    assert "f-clear-upper-1" not in char0["fact_ids"]
    assert "f-legacy-hair" in char0["fact_ids"]
    assert "f-lower-1" in char0["fact_ids"]
    if style == "ink_watercolor":
        assert "Neat auburn braid" in m0["prompt_en"]
        assert "Navy wool trousers" in m0["prompt_en"]
    else:
        assert "Neat braid" in m0["prompt_en"]
        assert "wool trousers" in m0["prompt_en"]

    # Chapter 2: composite robe suppressed atomically by clear upper; clear text absent; earlier lower survives.
    m1 = _fact_test_moment(harness, "sec-1")
    assert "velvet robe" not in m1["prompt_en"]
    assert "No upper garment" not in m1["prompt_en"]
    assert "f-clear-upper-2" not in m1["character_descriptions"][0]["fact_ids"]

    # Chapter 3: later set restores upper detail cleanly.
    m2 = _fact_test_moment(harness, "sec-2")
    assert "Dark travelling coat" in m2["prompt_en"]
    assert "No upper garment" not in m2["prompt_en"]

    # Clearing the ONLY remaining slot:
    # (a) with a resolvable backup moment in shortlist -> falls back to backup moment cleanly;
    # (b) with NO resolvable backup moment -> fails cleanly with appearance_unresolved.
    fb_sections = [(
        "sec-0", "Chapter 1", 0, [
            ("b-0", "Alice took off her only hat in the hall."),
            ("b-1", "Bob lit the brass lantern at the table."),
        ],
    )]
    alice_only_ent, alice_only_base = _anchored_character_items(_entity_item("ent-alice", "Alice"), fb_sections)
    alice_hat_only_pay = {
        **alice_only_base.raw_payload(),
        "visual_anchor_en": "Wide hat.",
        "parts": [{"slots": ["headwear"], "description_en": "Wide hat", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Шляпа"}],
    }
    alice_hat_only_card = replace(alice_only_base, payload=alice_hat_only_pay, payload_sha256=canonical_sha(alice_hat_only_pay))
    bob_ent, bob_card = _anchored_character_items(_entity_item("ent-bob", "Bob"), fb_sections, appearance_en="Broad shoulders")
    clear_only_hat = _anchored_fact_item(
        _fact_item("f-clear-only", "ent-alice", section_order=0, char_start=1, temporal_scope="episodic", desc_ru="Без шляпы", desc_en="No hat at all"),
        "headwear", operation="clear",
    )

    def _fallback_handler(include_backup: bool) -> Any:
        def _h(req: LLMRequest[Any], _n: int) -> Any:
            data = json.loads(req.input_text)
            if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
                b0 = data["blocks"][0]
                evs = [IllustrationCandidateEventV2DTO(
                    "ev-alice", "Алиса", "Алиса снимает шляпу.", "Первый кадр", "action",
                    TextEvidenceDTO(b0["block_id"], b0["text"], "Alice took off her only hat", 1),
                    (TextEvidenceDTO(b0["block_id"], b0["text"], "Alice", 1),), (), b0["block_id"],
                )]
                if include_backup:
                    b1 = data["blocks"][1]
                    evs.append(IllustrationCandidateEventV2DTO(
                        "ev-bob", "Боб", "Боб зажигает фонарь.", "Запасной кадр", "action",
                        TextEvidenceDTO(b1["block_id"], b1["text"], "Bob lit the brass lantern", 1),
                        (TextEvidenceDTO(b1["block_id"], b1["text"], "Bob", 1),), (), b1["block_id"],
                    ))
                return IllustrationCandidatesV2Response(
                    data["scene_id"], tuple(evs), None, tuple(b["source_unit_id"] for b in data["blocks"]), True,
                )
            if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
                c0 = next(c["candidate_id"] for c in data["candidates"] if "Алиса" in c["title_ru"])
                return IllustrationSelectionResponse(
                    selected_candidate_ids=(c0,),
                    selection_reasons_ru=(IllustrationSelectionReasonDTO(c0, "Основной момент"),),
                )
            return IllustrationPromptV2Response(
                "Subject 1 lights the lantern", "Centered", "Quiet room", "Medium shot", "Warm light",
                caption_en="Bob lights a brass lantern",
            )
        return _h

    harness_fb = _seed_book_with_registry(
        tmp_path, sections_spec=fb_sections,
        registry_items_spec=[alice_only_ent, alice_hat_only_card, bob_ent, bob_card, clear_only_hat],
        handler=_fallback_handler(include_backup=True), max_per_chapter=1, style=style,
        book_id=f"book-mr9a-only-fb-{style}",
    )
    await _drain_chapter_tasks(harness_fb)
    fb_moment = _fact_test_moment(harness_fb, "sec-0")
    assert fb_moment["title_ru"] == "Боб"
    assert "Broad shoulders" in fb_moment["prompt_en"]
    assert "No hat" not in fb_moment["prompt_en"]

    harness_unres = _seed_book_with_registry(
        tmp_path, sections_spec=fb_sections,
        registry_items_spec=[alice_only_ent, alice_hat_only_card, clear_only_hat],
        handler=_fallback_handler(include_backup=False), max_per_chapter=1, style=style,
        book_id=f"book-mr9a-only-unres-{style}",
    )
    await _drain_chapter_tasks(harness_unres)
    with harness_unres.uow.read_transaction() as tx:
        gen_u = tx.illustrations.get_generation(harness_unres.book_id, harness_unres.generation_id)
        assert gen_u is not None
        assert gen_u.state is IllustrationGenerationState.FAILED
        assert gen_u.reason_code == IllustrationReasonCode.APPEARANCE_UNRESOLVED.value


async def test_mr9a_mark_and_silhouette_lifetime_episodic_clear_restore_and_form_change(
    tmp_path: Path,
) -> None:
    """MR 9A: episodic mark/silhouette acts only in its scene; persistent state_change mark/silhouette
    survives into the next scene until confirmed clear (without emitting clear text), later set, or form change."""
    passages = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Alice arrived with a fresh cut and stooped shoulders.")]),
        ("sec-1", "Chapter 2", 1, [("b-1", "Alice stood quietly in the corridor the next day.")]),
        ("sec-2", "Chapter 3", 2, [("b-2", "Alice hid the cut and straightened her posture.")]),
        ("sec-3", "Chapter 4", 3, [("b-3", "Alice crossed the stone hall alone.")]),
        ("sec-4", "Chapter 5", 4, [("b-4", "Alice marked her cheek with chalk before the ritual.")]),
        ("sec-5", "Chapter 6", 5, [("b-5", "Alice shifted into a cat and then returned as a woman.")]),
    ]
    alice_base = _entity_item("ent-alice", "Alice")
    alice_ent, alice_card = _anchored_character_items(alice_base, passages, appearance_en="Default silhouette")
    # Add cat -> human form transition before sec-5 action to test form_boundary reset on state_change!
    cat_pos = format_position_key(5, 0, 1)
    human_return_pos = format_position_key(5, 0, 2)
    ent_pay = {
        **alice_ent.raw_payload(),
        "forms": [
            *alice_ent.raw_payload()["forms"],
            {"form_key": "cat", "family": "nonhuman", "age_band": None, "form_class_en": "cat", "known_at_position_key": cat_pos},
            {"form_key": "human", "family": "human", "age_band": "adult", "form_class_en": "woman", "known_at_position_key": human_return_pos},
        ],
    }
    alice_ent = replace(alice_ent, payload=ent_pay, payload_sha256=canonical_sha(ent_pay))

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=passages,
        registry_items_spec=[
            alice_ent, alice_card,
            _anchored_fact_item(_fact_item("f-hair", "ent-alice", section_order=0, char_start=1, temporal_scope="permanent", desc_ru="Волосы", desc_en="Short dark hair"), "hair"),
            # Scene 0: persistent state_change mark + silhouette, plus episodic mark (same scene only).
            _anchored_fact_item(_fact_item("f-sc-mark", "ent-alice", section_order=0, char_start=2, temporal_scope="state_change", desc_ru="Свежий порез", desc_en="Fresh scar on temple"), "mark"),
            _anchored_fact_item(_fact_item("f-sc-sil", "ent-alice", section_order=0, char_start=3, temporal_scope="state_change", desc_ru="Сутулая поза", desc_en="Stooped narrow silhouette"), "silhouette"),
            _anchored_fact_item(_fact_item("f-ep-face", "ent-alice", section_order=0, char_start=4, temporal_scope="episodic", desc_ru="Сажа на щеке", desc_en="Soot smudge on cheek"), "face"),
            # Scene 2: confirmed state_change clear on mark & silhouette (no clear text emitted!).
            _anchored_fact_item(_fact_item("f-clear-mark", "ent-alice", section_order=2, char_start=1, temporal_scope="state_change", desc_ru="Шрам скрыт", desc_en="No visible scar"), "mark", operation="clear"),
            _anchored_fact_item(_fact_item("f-clear-sil", "ent-alice", section_order=2, char_start=2, temporal_scope="state_change", desc_ru="Без сутулости", desc_en="No stoop"), "silhouette", operation="clear"),
            # Scene 4: new state_change mark restores mark cleanly; resets after Scene 5 form change.
            _anchored_fact_item(_fact_item("f-mark-2", "ent-alice", section_order=4, char_start=1, temporal_scope="state_change", desc_ru="Меловая метка", desc_en="Pale chalk mark on cheek"), "mark"),
        ],
        handler=_fact_test_handler("Alice"),
        book_id="book-mr9a-mark-sil-life",
    )
    await _drain_chapter_tasks(harness)

    # Scene 0: all three present (state_change mark + silhouette + episodic face).
    m0 = _fact_test_moment(harness, "sec-0")
    assert "Fresh scar on temple" in m0["prompt_en"]
    assert "Stooped narrow silhouette" in m0["prompt_en"]
    assert "Soot smudge on cheek" in m0["prompt_en"]

    # Scene 1 (next scene): episodic face expires; persistent state_change mark & silhouette survive!
    m1 = _fact_test_moment(harness, "sec-1")
    assert "Soot smudge on cheek" not in m1["prompt_en"]
    assert "Fresh scar on temple" in m1["prompt_en"]
    assert "Stooped narrow silhouette" in m1["prompt_en"]

    # Scene 2 & Scene 3: confirmed state_change clear suppresses mark & silhouette (and card silhouette assumption)
    # across scenes without emitting clear text; permanent hair remains.
    for sid in ("sec-2", "sec-3"):
        m = _fact_test_moment(harness, sid)
        assert "Short dark hair" in m["prompt_en"]
        assert "Fresh scar on temple" not in m["prompt_en"]
        assert "Stooped narrow silhouette" not in m["prompt_en"]
        assert "Default silhouette" not in m["prompt_en"]
        assert "No visible scar" not in m["prompt_en"]
        assert "No stoop" not in m["prompt_en"]

    # Scene 4: later set restores mark cleanly.
    m4 = _fact_test_moment(harness, "sec-4")
    assert "Pale chalk mark on cheek" in m4["prompt_en"]
    assert "No visible scar" not in m4["prompt_en"]

    # Scene 5 (after human -> cat -> human form change): prior state_change mark & state_change clear reset!
    m5 = _fact_test_moment(harness, "sec-5")
    assert "Short dark hair" in m5["prompt_en"]
    assert "Pale chalk mark on cheek" not in m5["prompt_en"]
    assert "Default silhouette" in m5["prompt_en"]


async def test_mr9b_permanent_traits_survive_props_generic_mentions_and_allow_confirmed_changes(
    tmp_path: Path,
) -> None:
    """MR 9B: after extraction refinement, permanent glasses survive scenes with handheld props, permanent build
    survives generic mentions, hair + beard both survive, confirmed accessory replacement/clear and genuine
    appearance change stay allowed, episodic invisibility/injury stays scene-scoped, and adult-role vs child
    title yield distinct age bands."""
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.illustration_appearance import build_form_key

    extract_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "реквизит в руках" in extract_instr and "носимое" in extract_instr
    assert "ярлыков" in extract_instr and "временная невидимость" in extract_instr
    assert "травма на сцену" in extract_instr and "титул сверяй" in extract_instr
    assert "не-взрослого" in extract_instr and 'form_class_en="time jump"' in extract_instr
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Flitwick", "Quirrell", "Dumbledore", "Гарри", "Хогвартс", "Дурсль"):
        assert forbidden not in extract_instr

    passages = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Alice held a carved wooden wand while wearing round taped glasses and a faded scar.")]),
        ("sec-1", "Chapter 2", 1, [("b-1", "Alice turned briefly invisible with a scraped knee, still clutching a letter.")]),
        ("sec-2", "Chapter 3", 2, [("b-2", "Alice swapped into dark brass goggles before taking them off by the door.")]),
        ("sec-3", "Chapter 4", 3, [("b-3", "Alice took off her glasses in the quiet study.")]),
    ]
    fk_child = build_form_key("human", "girl", "child")
    leo_ent, leo_card = _anchored_character_items(_entity_item("ent-alice", "Alice"), passages, appearance_en="Slender child frame")
    leo_ent_pay = {**leo_ent.raw_payload(), "forms": [{**leo_ent.raw_payload()["forms"][0], "form_key": fk_child, "age_band": "child", "form_class_en": "girl"}]}
    leo_card_pay = {**leo_card.raw_payload(), "form_key": fk_child, "age_band": "child", "form_class_en": "girl"}
    leo_ent = replace(leo_ent, payload=leo_ent_pay, payload_sha256=canonical_sha(leo_ent_pay))
    leo_card = replace(leo_card, payload=leo_card_pay, payload_sha256=canonical_sha(leo_card_pay))

    def _f(fid: str, sec: int, ch: int, slot: str, desc_en: str, *, scope: str = "permanent", op: str = "set") -> RegistryItem:
        base = _anchored_fact_item(
            _fact_item(fid, "ent-alice", section_order=sec, char_start=ch, temporal_scope=scope, desc_ru="Деталь", desc_en=desc_en),
            slot, operation=op,
        )
        pay = {**base.raw_payload(), "form_key": fk_child, "extract_rules_version": 3}
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=passages,
        registry_items_spec=[
            leo_ent, leo_card,
            # Permanent traits (handheld wand & letter are NOT extracted into accessory!).
            _f("f-glasses", 0, 1, "accessory", "Round taped glasses", scope="permanent"),
            _f("f-scar", 0, 2, "mark", "Faint forehead scar", scope="permanent"),
            _f("f-turban", 0, 3, "headwear", "Wrapped dark turban", scope="permanent"),
            # Scene 1: temporary invisibility + single-scene injury are episodic (scene-scoped only!).
            _f("f-invis", 1, 1, "surface", "Faint translucent outline", scope="episodic"),
            _f("f-injury", 1, 2, "mark", "Fresh scraped knee", scope="episodic"),
            # Scene 2: confirmed accessory replacement (allowed!).
            _f("f-goggles", 2, 1, "accessory", "Dark brass goggles", scope="episodic"),
            # Scene 3: confirmed accessory removal (clear -> allowed, no clear text!).
            _f("f-clear-glasses", 3, 1, "accessory", "No glasses", scope="state_change", op="clear"),
        ],
        handler=_fact_test_handler("Alice"),
        book_id="book-mr9b-perm-traits",
    )
    await _drain_chapter_tasks(harness)

    # Scene 0 & Scene 1: child with playful title keeps child label, permanent glasses & turban survive alongside
    # handheld prop scenes, and episodic invisibility/injury stay in Scene 1 only.
    m0 = _fact_test_moment(harness, "sec-0")
    m1 = _fact_test_moment(harness, "sec-1")
    m2 = _fact_test_moment(harness, "sec-2")
    m3 = _fact_test_moment(harness, "sec-3")
    assert m0["character_descriptions"][0]["form_label"] == "human: girl, child"
    assert "Round taped glasses" in m0["prompt_en"] and "Wrapped dark turban" in m0["prompt_en"]
    assert "Round taped glasses" in m1["prompt_en"] and "Faint translucent outline" in m1["prompt_en"] and "Fresh scraped knee" in m1["prompt_en"]
    # Scene 2: episodic invisibility & injury gone; permanent scar & turban remain; confirmed goggles replace glasses for Scene 2!
    assert "Faint translucent outline" not in m2["prompt_en"] and "Fresh scraped knee" not in m2["prompt_en"]
    assert "Faint forehead scar" in m2["prompt_en"] and "Wrapped dark turban" in m2["prompt_en"]
    assert "Dark brass goggles" in m2["prompt_en"] and "Round taped glasses" not in m2["prompt_en"]
    # Scene 3: confirmed clear removes glasses cleanly without emitting "No glasses".
    assert "Round taped glasses" not in m3["prompt_en"] and "No glasses" not in m3["prompt_en"]

    # Second check: permanent build survives generic mention, separate hair + beard both survive,
    # and short adult professor gets adult label (not child!).
    fk_adult = build_form_key("human", "professor", "adult")
    sec_b = [
        ("sec-0", "Ch 1", 0, [("b-0", "Alice, a tiny professor with long silver hair, a long silver beard, and a beefy frame, stood.")]),
        ("sec-1", "Ch 2", 1, [("b-1", "Alice, the figure in the corridor, nodded quietly.")]),
    ]
    elder_ent, elder_card = _anchored_character_items(_entity_item("ent-alice", "Alice"), sec_b, appearance_en="Default frame")
    elder_ent_pay = {
        **elder_ent.raw_payload(),
        "aliases": ["the figure"],
        "forms": [
            {"form_key": fk_adult, "family": "human", "age_band": "adult", "form_class_en": "professor", "known_at_position_key": format_position_key(0, 0, 1)},
            {"form_key": fk_adult, "family": "human", "age_band": None, "form_class_en": "person", "known_at_position_key": format_position_key(1, 0, 1)},
        ],
    }
    elder_card_pay = {**elder_card.raw_payload(), "form_key": fk_adult, "age_band": "adult", "form_class_en": "professor"}
    elder_ent = replace(elder_ent, payload=elder_ent_pay, payload_sha256=canonical_sha(elder_ent_pay))
    elder_card = replace(elder_card, payload=elder_card_pay, payload_sha256=canonical_sha(elder_card_pay))

    def _fe(fid: str, slot: str, desc_en: str) -> RegistryItem:
        base = _anchored_fact_item(
            _fact_item(fid, "ent-alice", section_order=0, char_start=2, temporal_scope="permanent", desc_ru="Черта", desc_en=desc_en),
            slot,
        )
        pay = {**base.raw_payload(), "form_key": fk_adult, "extract_rules_version": 3}
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    harness_b = _seed_book_with_registry(
        tmp_path,
        sections_spec=sec_b,
        registry_items_spec=[
            elder_ent, elder_card,
            _fe("f-build", "silhouette", "Tiny stout adult frame"),
            _fe("f-hair", "hair", "Long silver hair"),
            _fe("f-beard", "hair", "Long silver beard"),
            _fe("f-specs", "accessory", "Half-moon spectacles"),
        ],
        handler=_fact_test_handler("Alice"),
        book_id="book-mr9b-elder",
    )
    await _drain_chapter_tasks(harness_b)
    mb = _fact_test_moment(harness_b, "sec-1")
    char_b = mb["character_descriptions"][0]
    assert char_b["form_label"] == "human: professor, adult"
    assert "Tiny stout adult frame" in mb["prompt_en"]
    assert "Long silver hair" in mb["prompt_en"]
    assert "Long silver beard" in mb["prompt_en"]
    assert "Half-moon spectacles" in mb["prompt_en"]


def test_mr1_compose_monochrome_prompt_emits_safe_form_prefix_for_appearances_and_mappings() -> None:
    """MR 1: verbatim compose_monochrome_prompt emits form_label prefix for both IllustrationAppearance and Mapping,
    strips technical family prefixes, drops empty/generic/Cyrillic prefixes, and sanitizes monochrome colors."""
    old_man = IllustrationAppearance(
        entity_id="ent-old",
        name_ru="старик",
        description_ru="старик",
        description_en="Tiny, very short stature, Violet cloak.",
        form_label="human: old man, adult",
    )
    generic_person = {"entity_id": "ent-p", "description_en": "Dark coat.", "form_label": "human: person"}
    generic_human = {"entity_id": "ent-h", "description_en": "Pale face.", "form_label": "human"}
    generic_nonhuman = {"entity_id": "ent-nh", "description_en": "Glossy wings.", "form_label": "nonhuman"}
    cyrillic_label = {"entity_id": "ent-cyr", "description_en": "Wool shawl.", "form_label": "human: старик, adult"}
    brown_owl = {"entity_id": "ent-owl", "description_en": "Feathered wings.", "form_label": "nonhuman: brown owl"}

    wc_prompt = compose_monochrome_prompt(
        "Subject 1 bows beside Subject 2.",
        [old_man, brown_owl],
        "ink_watercolor",
        verbatim_appearances=True,
    )
    assert "Subject 1 (old man, adult): Tiny, very short stature, Violet cloak." in wc_prompt
    assert "Subject 2 (brown owl): Feathered wings." in wc_prompt

    mono_prompt = compose_monochrome_prompt(
        "Subject 1 stands quietly.",
        [generic_person, generic_human, generic_nonhuman, cyrillic_label, brown_owl],
        "monochrome_ink",
        verbatim_appearances=True,
    )
    assert "Subject 1: Dark coat." in mono_prompt
    assert "Subject 2: Pale face." in mono_prompt
    assert "Subject 3: Glossy wings." in mono_prompt
    assert "Subject 4: Wool shawl." in mono_prompt
    assert "Subject 5 (owl): Feathered wings." in mono_prompt
    assert "brown" not in mono_prompt.casefold()


async def test_mr1_single_mention_form_label_monochrome_sanitization_and_prompt_cache_recompose(
    tmp_path: Path,
) -> None:
    """MR 1: one-off tiny old man without DESIGN card gets `(old man, adult)`, monochrome chromatic forms
    (`brown owl`/`green snake`) pass validate_moment, leaked entity names/Cyrillic are stripped,
    cached pre-MR1 PROMPT recomposes `prompt_en` with 0 extra PROMPT calls, and empty parts stay unresolved."""
    from sqlalchemy import update
    from linguary.adapters.db.illustration_models import IllustrationScopeRow
    from linguary.application.illustrations import revoke_active_in_transaction
    from linguary.domain.book_conditions import thaw
    from linguary.domain.illustration_appearance import TIME_JUMP_FORM_KEY, build_form_key

    # 1. Tiny old man (mention_count=1, NO DESIGN card) in ink_watercolor + warm PROMPT cache recomposition.
    sec_old = [("sec-0", "Chapter 1", 0, [("b-0", "A tiny old man in a violet cloak bowed politely on the street.")])]
    old_ent, _ = _anchored_character_items(_entity_item("ent-old", "tiny old man"), sec_old)
    fk_adult = build_form_key("human", "old man", "adult")
    old_ent_pay = {
        **old_ent.raw_payload(),
        "forms": [{
            "form_key": fk_adult, "family": "human", "age_band": "adult",
            "form_class_en": "old man", "known_at_position_key": format_position_key(0, 0, 12),
        }],
    }
    old_ent = replace(old_ent, payload=old_ent_pay, payload_sha256=canonical_sha(old_ent_pay))

    def _p_fact(fid: str, eid: str, slot: str, desc_en: str, *, sec: int = 0, pos: int = 1, fk: str = fk_adult) -> RegistryItem:
        base = _anchored_fact_item(
            _fact_item(fid, eid, section_order=sec, char_start=pos, temporal_scope="permanent", desc_ru="Черта", desc_en=desc_en),
            slot,
        )
        pay = {**base.raw_payload(), "form_key": fk, "extract_rules_version": 3}
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    prompt_calls = 0

    def _old_handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req, _chapter_event_v2(data["blocks"][0], action="A tiny old man", participants=("tiny old man",)),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        prompt_calls += 1
        return _chapter_prompt_v2(req, "Subject 1 bows politely on the quiet street", caption_en="An old man bows on the street")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sec_old,
        registry_items_spec=[
            old_ent,  # intentionally NO DESIGN card!
            _p_fact("f-stature", "ent-old", "silhouette", "Tiny, very short stature", pos=2),
            _p_fact("f-cloak", "ent-old", "upper", "Violet cloak", pos=10),
        ],
        handler=_old_handler,
        style="ink_watercolor",
        book_id="book-mr1-old-man",
    )
    await _drain_chapter_tasks(harness)
    assert prompt_calls == 1
    m0 = _fact_test_moment(harness, "sec-0")
    assert "Subject 1 (old man, adult): Tiny, very short stature, Violet cloak." in m0["prompt_en"]

    # Simulate pre-MR1 cached CHAPTER (v3 fingerprint) + pre-MR1 cached PROMPT (same scene_composition_en,
    # OLD prompt_en without `(old man, adult)`). Gen 2 MUST miss CHAPTER cache, REUSE cached PROMPT (0 new LLM calls),
    # and deterministically recompose `prompt_en` with `(old man, adult)`!
    with harness.uow.read_transaction() as tx:
        ch1_scope = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0")[0]
        p1_scope = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-0")[0]
        reg_items, _ = tx.illustrations.query_registry_items(harness.generation_id)
        gen1 = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert ch1_scope.payload is not None and p1_scope.payload is not None and gen1 is not None and gen1.registry_sha256 is not None
        stale_prompt_payload = {
            **thaw(p1_scope.payload),
            "prompt_en": p1_scope.payload["prompt_en"].replace("Subject 1 (old man, adult):", "Subject 1:"),
        }
        assert "Subject 1 (old man, adult):" not in stale_prompt_payload["prompt_en"]
    with harness.uow._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == ch1_scope.id)
            .values(input_sha256="0" * 64)
        )
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == p1_scope.id)
            .values(payload_json=stale_prompt_payload, output_sha256=canonical_sha(stale_prompt_payload))
        )
        session.commit()

    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="force_new")
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id, settings_id=head.settings_id, request_key="req-mr1-prompt-recompose",
            source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        tx.illustrations.upsert_registry_items(gen2.id, [replace(item, generation_id=gen2.id) for item in reg_items])
        gen2 = tx.illustrations.seal_registry(harness.book_id, gen2.id, registry_sha256=gen1.registry_sha256)
        gen2 = tx.illustrations.update_generation_state(harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None)
        harness.generation_id = gen2.id
        harness.chapter.plan_chapter_scopes(tx, gen2, snap)
    await _drain_chapter_tasks(harness)

    assert prompt_calls == 1  # cached PROMPT reused without an extra LLM call!
    m0_rebuilt = _fact_test_moment(harness, "sec-0")
    assert "Subject 1 (old man, adult): Tiny, very short stature, Violet cloak." in m0_rebuilt["prompt_en"]
    with harness.uow.read_transaction() as tx:
        p2_scope = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-0")[0]
        assert p2_scope.summary.get("reused_from_scope_id") == p1_scope.id
        assert p2_scope.summary["characters"][0]["form_label"] == "human: old man, adult"

    # When description_en actually changes in Gen 3, PROMPT.input_sha256 changes and runs a fresh PROMPT call.
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="force_new_desc")
        gen3, _ = tx.illustrations.create_or_get_generation(
            harness.book_id, settings_id=head.settings_id, request_key="req-mr1-desc-changed",
            source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen3 = tx.illustrations.seal_manifest(harness.book_id, gen3.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        updated_items = [
            replace(item, generation_id=gen3.id)
            for item in (*reg_items, _p_fact("f-hat", "ent-old", "headwear", "Pointed hat", pos=11))
        ]
        tx.illustrations.upsert_registry_items(gen3.id, updated_items)
        gen3 = tx.illustrations.seal_registry(harness.book_id, gen3.id, registry_sha256=canonical_sha([i.payload_sha256 for i in updated_items]))
        gen3 = tx.illustrations.update_generation_state(harness.book_id, gen3.id, state=IllustrationGenerationState.QUEUED, reason_code=None)
        harness.generation_id = gen3.id
        harness.chapter.plan_chapter_scopes(tx, gen3, snap)
    await _drain_chapter_tasks(harness)
    assert prompt_calls == 2
    assert "Subject 1 (old man, adult): Tiny, very short stature, Violet cloak, Pointed hat." in _fact_test_moment(harness, "sec-0")["prompt_en"]

    # 2. Monochrome chromatic forms (`brown owl`, `green snake`) + leaked proper name / Cyrillic in form_class_en.
    sec_mono = [("sec-0", "Chapter 1", 0, [("b-0", "A brown owl perched near a green snake as Harry watched.")])]
    fk_owl = build_form_key("nonhuman", "brown owl", None)
    fk_snake = build_form_key("nonhuman", "green snake", None)
    fk_boy = build_form_key("human", "boy", "child")
    owl_ent, _ = _anchored_character_items(_entity_item("ent-owl", "brown owl"), sec_mono)
    snake_ent, _ = _anchored_character_items(_entity_item("ent-snake", "green snake"), sec_mono)
    harry_ent, _ = _anchored_character_items(_entity_item("ent-harry", "Harry"), sec_mono)
    owl_pay = {**owl_ent.raw_payload(), "forms": [{"form_key": fk_owl, "family": "nonhuman", "age_band": None, "form_class_en": "brown owl", "known_at_position_key": format_position_key(0, 0, 10)}]}
    snake_pay = {**snake_ent.raw_payload(), "forms": [{"form_key": fk_snake, "family": "nonhuman", "age_band": None, "form_class_en": "green snake", "known_at_position_key": format_position_key(0, 0, 35)}]}
    harry_pay = {**harry_ent.raw_payload(), "forms": [{"form_key": fk_boy, "family": "human", "age_band": "child", "form_class_en": "Harry boy", "known_at_position_key": format_position_key(0, 0, 44)}]}
    owl_ent = replace(owl_ent, payload=owl_pay, payload_sha256=canonical_sha(owl_pay))
    snake_ent = replace(snake_ent, payload=snake_pay, payload_sha256=canonical_sha(snake_pay))
    harry_ent = replace(harry_ent, payload=harry_pay, payload_sha256=canonical_sha(harry_pay))

    def _mono_handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    data["blocks"][0],
                    action="A brown owl perched near a green snake as Harry watched",
                    participants=("brown owl", "green snake", "Harry"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        return _chapter_prompt_v2(
            req,
            "Subject 1 perches beside Subject 2 as Subject 3 watches",
            caption_en="An owl perches near a snake",
        )

    harness_mono = _seed_book_with_registry(
        tmp_path,
        sections_spec=sec_mono,
        registry_items_spec=[
            owl_ent, snake_ent, harry_ent,
            _p_fact("f-owl", "ent-owl", "surface", "Speckled brown feathers", pos=2, fk=fk_owl),
            _p_fact("f-snake", "ent-snake", "surface", "Coiled green scales", pos=20, fk=fk_snake),
            _p_fact("f-harry", "ent-harry", "hair", "Black hair", pos=40, fk=fk_boy),
        ],
        handler=_mono_handler,
        style="monochrome_ink",
        book_id="book-mr1-mono-forms",
    )
    await _drain_chapter_tasks(harness_mono)
    m_mono = _fact_test_moment(harness_mono, "sec-0")
    assert "Subject 1 (owl): Speckled feathers." in m_mono["prompt_en"]
    assert "Subject 2 (snake): Coiled scales." in m_mono["prompt_en"]
    assert "Subject 3 (human, child): Black hair." in m_mono["prompt_en"]
    assert "Harry" not in m_mono["prompt_en"]
    assert "brown" not in m_mono["prompt_en"].casefold()
    assert "green" not in m_mono["prompt_en"].casefold()

    # 2b. Anonymous creatures/roles outside any hardcoded list (`a large tawny owl`, `old fisherman`)
    #     preserve their form_label, while color surnames (`Mr Brown`, `Sirius Black`) stay protected.
    sec_anon = [
        (
            "sec-0",
            "Chapter 1",
            0,
            [("b-0", "A large tawny owl swooped past an old fisherman and Mr Brown.")],
        )
    ]
    fk_tawny = build_form_key("nonhuman", "tawny owl", None)
    fk_fisher = build_form_key("human", "old fisherman", "adult")
    fk_brown = build_form_key("human", "man", "adult")
    tawny_ent, _ = _anchored_character_items(_entity_item("ent-tawny", "a large tawny owl", aliases=["a large tawny owl", "the tawny owl"]), sec_anon, evidence_names=("A large tawny owl",))
    fisher_ent, _ = _anchored_character_items(_entity_item("ent-fisher", "old fisherman", aliases=["an old fisherman", "old fisherman"]), sec_anon, evidence_names=("old fisherman",))
    brown_ent, _ = _anchored_character_items(_entity_item("ent-brown", "Mr Brown", aliases=["Mr Brown"]), sec_anon, evidence_names=("Mr Brown",))
    tawny_pay = {**tawny_ent.raw_payload(), "forms": [{"form_key": fk_tawny, "family": "nonhuman", "age_band": None, "form_class_en": "tawny owl", "known_at_position_key": format_position_key(0, 0, 17)}]}
    fisher_pay = {**fisher_ent.raw_payload(), "forms": [{"form_key": fk_fisher, "family": "human", "age_band": "adult", "form_class_en": "old fisherman", "known_at_position_key": format_position_key(0, 0, 47)}]}
    brown_pay = {**brown_ent.raw_payload(), "forms": [{"form_key": fk_brown, "family": "human", "age_band": "adult", "form_class_en": "Brown man", "known_at_position_key": format_position_key(0, 0, 60)}]}
    tawny_ent = replace(tawny_ent, payload=tawny_pay, payload_sha256=canonical_sha(tawny_pay))
    fisher_ent = replace(fisher_ent, payload=fisher_pay, payload_sha256=canonical_sha(fisher_pay))
    brown_ent = replace(brown_ent, payload=brown_pay, payload_sha256=canonical_sha(brown_pay))

    def _anon_handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(
                    data["blocks"][0],
                    action="A large tawny owl swooped past an old fisherman and Mr Brown",
                    participants=("A large tawny owl", "old fisherman", "Mr Brown"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        return _chapter_prompt_v2(
            req,
            "Subject 1 swoops past Subject 2 and Subject 3",
            caption_en="A tawny owl swoops past two men",
        )

    harness_anon = _seed_book_with_registry(
        tmp_path,
        sections_spec=sec_anon,
        registry_items_spec=[
            tawny_ent, fisher_ent, brown_ent,
            _p_fact("f-tawny", "ent-tawny", "surface", "Wide speckled wings", pos=2, fk=fk_tawny),
            _p_fact("f-fisher", "ent-fisher", "upper", "Weathered wool sweater", pos=35, fk=fk_fisher),
            _p_fact("f-brown", "ent-brown", "upper", "Dark wool overcoat", pos=50, fk=fk_brown),
        ],
        handler=_anon_handler,
        style="ink_watercolor",
        book_id="book-mr1-anon-and-color-surname",
    )
    await _drain_chapter_tasks(harness_anon)
    m_anon = _fact_test_moment(harness_anon, "sec-0")
    assert "Subject 1 (tawny owl): Wide speckled wings." in m_anon["prompt_en"]
    assert "Subject 2 (old fisherman, adult): Weathered wool sweater." in m_anon["prompt_en"]
    assert "Subject 3 (human, adult): Dark wool overcoat." in m_anon["prompt_en"]
    assert "Brown man" not in m_anon["prompt_en"]

    # 3. Empty resolved parts after time_jump (only infant swaddle) MUST stay APPEARANCE_UNRESOLVED
    #    (no unconditional fallback to form_label).
    sec_empty = [
        ("sec-0", "Ch 1", 0, [("b-0", "Alice slept in blankets.")]),
        ("sec-1", "Ch 2", 1, [("b-1", "Alice stood by the window.")]),
    ]
    fk_inf = build_form_key("human", "baby", "infant")
    fk_leg = build_form_key("human", "human", None)
    empty_ent, _ = _anchored_character_items(_entity_item("ent-alice", "Alice"), sec_empty)
    empty_pay = {
        **empty_ent.raw_payload(),
        "forms": [
            {"form_key": fk_inf, "family": "human", "age_band": "infant", "form_class_en": "baby", "known_at_position_key": format_position_key(0, 0, 5)},
            {"form_key": TIME_JUMP_FORM_KEY, "family": None, "age_band": None, "form_class_en": "time jump", "known_at_position_key": format_position_key(1, 0, 0)},
            {"form_key": fk_leg, "family": "human", "age_band": None, "form_class_en": "girl", "known_at_position_key": format_position_key(1, 0, 5)},
        ],
    }
    empty_ent = replace(empty_ent, payload=empty_pay, payload_sha256=canonical_sha(empty_pay))
    harness_empty = _seed_book_with_registry(
        tmp_path,
        sections_spec=sec_empty,
        registry_items_spec=[
            empty_ent,
            _p_fact("f-swaddle", "ent-alice", "upper", "Wrapped in blankets", sec=0, pos=5, fk=fk_inf),
        ],
        handler=_fact_test_handler("Alice"),
        book_id="book-mr1-empty-parts",
    )
    await _drain_chapter_tasks(harness_empty)
    with harness_empty.uow.read_transaction() as tx:
        ch1 = tx.illustrations.list_scopes(harness_empty.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        assert ch1.state is IllustrationScopeState.FAILED
        assert ch1.reason_code == IllustrationReasonCode.APPEARANCE_UNRESOLVED.value


async def test_mr1_chapter_pipeline_harry_post_jump_indelible_traits_and_slot_facets(
    tmp_path: Path,
) -> None:
    """MR 1: end-to-end chapter rendering transfers permanent scar + jet-black hair across time_jump/age_barrier
    before block 17, suppresses invented child-card hair, and keeps non-conflicting hair/face/silhouette facets."""
    from linguary.domain.illustration_appearance import TIME_JUMP_FORM_KEY, build_form_key

    fk_inf = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "boy", "child")
    sections = [
        ("sec-0", "Ch 1", 0, [("b-0", "Alice slept in blankets with jet-black hair and a lightning scar.")]),
        ("sec-1", "Ch 2", 1, [("b-1", "Alice woke up inside the small cupboard.")]),
        ("sec-2", "Ch 3", 2, [("b-2", "Alice stepped into the sunlit kitchen.")]),
    ]
    leo_ent, leo_base_card = _anchored_character_items(_entity_item("ent-alice", "Alice"), sections)
    leo_ent_pay = {
        **leo_ent.raw_payload(),
        "forms": [
            {"form_key": fk_inf, "family": "human", "age_band": "infant", "form_class_en": "baby", "known_at_position_key": format_position_key(0, 0, 5)},
            {"form_key": TIME_JUMP_FORM_KEY, "family": None, "age_band": None, "form_class_en": "time jump", "known_at_position_key": format_position_key(1, 0, 0)},
            {"form_key": fk_child, "family": "human", "age_band": "child", "form_class_en": "boy", "known_at_position_key": format_position_key(1, 0, 5)},
        ],
    }
    leo_card_pay = {
        **leo_base_card.raw_payload(),
        "form_key": fk_child,
        "age_band": "child",
        "form_class_en": "boy",
        "design_cutoff_position_key": format_position_key(1, 0, 5),
        "visual_anchor_en": "Slender boy frame, Muted brown hair.",
        "parts": [
            {"slots": ["silhouette"], "description_en": "Slender boy frame", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт"},
            {"slots": ["hair"], "description_en": "Muted brown hair", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Выдуманные волосы"},
        ],
    }
    leo_ent = replace(leo_ent, payload=leo_ent_pay, payload_sha256=canonical_sha(leo_ent_pay))
    leo_card = replace(
        leo_base_card,
        item_key=f"card:ent-alice:{fk_child}",
        position_key=format_position_key(1, 0, 5),
        payload=leo_card_pay,
        payload_sha256=canonical_sha(leo_card_pay),
    )

    def _f(fid: str, sec: int, pos: int, slot: str, desc_en: str, fk: str) -> RegistryItem:
        base = _anchored_fact_item(
            _fact_item(fid, "ent-alice", section_order=sec, char_start=pos, temporal_scope="permanent", desc_ru="Черта", desc_en=desc_en),
            slot,
        )
        pay = {**base.raw_payload(), "form_key": fk, "extract_rules_version": 3}
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            leo_ent, leo_card,
            _f("f-swaddle", 0, 1, "upper", "Wrapped in blankets", fk_inf),
            _f("f-ch1-hair", 0, 2, "hair", "Jet-black hair", fk_inf),
            _f("f-ch1-scar", 0, 3, "mark", "Lightning-shaped scar on forehead", fk_inf),
            # Ch. 3 adds fringe, thin face, bright green eyes, small skinny build + knobbly knees:
            _f("f-ch2-fringe", 2, 1, "hair", "Thick fringe hiding forehead", fk_child),
            _f("f-ch2-face", 2, 2, "face", "Thin face", fk_child),
            _f("f-ch2-eyes", 2, 3, "face", "Bright green eyes", fk_child),
            _f("f-ch2-build", 2, 4, "silhouette", "Small and skinny", fk_child),
            _f("f-ch2-knees", 2, 5, "silhouette", "Knobbly knees", fk_child),
        ],
        handler=_fact_test_handler("Alice"),
        style="ink_watercolor",
        book_id="book-mr1-harry-jump",
    )
    await _drain_chapter_tasks(harness)
    early_m = _fact_test_moment(harness, "sec-1")
    late_m = _fact_test_moment(harness, "sec-2")

    # Early Ch. 2 (before description): scar + jet-black hair transferred, muted brown hair suppressed!
    assert "Subject 1 (boy, child): Slender boy frame, Jet-black hair, Lightning-shaped scar on forehead." in early_m["prompt_en"]
    assert "Muted brown hair" not in early_m["prompt_en"]
    assert "Wrapped in blankets" not in early_m["prompt_en"]

    # Later chapter: permanent facets merge across silhouette, hair (jet-black + fringe), face (thin face + green eyes), plus scar!
    assert (
        "Subject 1 (boy, child): Small and skinny, Knobbly knees, Jet-black hair, "
        "Thick fringe hiding forehead, Thin face, Bright green eyes, Lightning-shaped scar on forehead."
    ) in late_m["prompt_en"]


async def test_mr4_source_variant_caption_name_prompt_instructions_and_cache_invalidation(
    tmp_path: Path,
) -> None:
    """MR 4: source_variant (conditions + language fallback), spoiler-free caption_name vs source_name,
    PROMPT.input_sha256 sensitivity, and book-neutral PROMPT rules for elongated creatures & caption_en."""
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.book_conditions import BookConditions, thaw

    # 1. PROMPT v2 instructions contain elongated-creature silhouette & caption_en rules and remain book-neutral.
    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "вытянутых существ" in prompt_instr and "головы к хвосту" in prompt_instr
    assert "caption_name" in prompt_instr and "source_variant" in prompt_instr
    assert "action_en, staging_en и setting_en запрещены" in prompt_instr
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Dumbledore", "Hagrid", "Гарри", "Хогвартс", "Дурсль"):
        assert forbidden not in prompt_instr

    # 2. End-to-end PROMPT receives source_variant="uk" from BookConditions and distinct spoiler-free caption_name
    #    (while keeping source_name unchanged and NOT leaking caption_name into prompt_en!).
    b0 = "A hooded stranger walked down the stone lane."
    b1 = "Albus bowed quietly beside the iron gate."
    b2 = "The hooded stranger lifted a brass lantern on the pavement."
    sections = [("sec-0", "Chapter 1", 0, [("b-0", b0), ("b-1", b1), ("b-2", b2)])]

    p0 = format_position_key(0, 0, len("A hooded stranger"))
    p2_start = len("The ")
    p2_end = p2_start + len("hooded stranger")
    p2 = format_position_key(0, 2, p2_end)
    albus_pay = {
        "schema_version": 2,
        "entity_id": "ent-albus",
        "entity_kind": "person",
        "canonical_name": "Albus",
        "aliases": ["hooded stranger"],
        "alias_first_positions": {
            "hooded stranger": format_position_key(0, 0, 2),
            "Albus": format_position_key(0, 1, 0),
        },
        "occurrences": [
            {"occurrence_key": canonical_sha(("b-0", 2, len("A hooded stranger"), "person")), "block_id": "b-0", "char_start": 2, "char_end": len("A hooded stranger")},
            {"occurrence_key": canonical_sha(("b-1", 0, len("Albus"), "person")), "block_id": "b-1", "char_start": 0, "char_end": len("Albus")},
            {"occurrence_key": canonical_sha(("b-2", p2_start, p2_end, "person")), "block_id": "b-2", "char_start": p2_start, "char_end": p2_end},
        ],
        "forms": [{"form_key": "human:adult", "family": "human", "age_band": "adult", "form_class_en": "old man", "known_at_position_key": p0}],
        "section_orders": [0],
        "mention_count": 3,
        "first_position_key": format_position_key(0, 0, 2),
    }
    albus_ent = RegistryItem(
        "placeholder", IllustrationRegistryKind.ENTITY, "ent-albus", "ent-albus",
        TIMELESS_POSITION_KEY, False, canonical_sha(albus_pay), albus_pay,
    )
    albus_card_pay = {
        "schema_version": 2, "entity_id": "ent-albus", "form_key": "human:adult",
        "family": "human", "age_band": "adult", "form_class_en": "old man",
        "design_cutoff_position_key": p0, "visual_anchor_en": "Tall slender frame.",
        "parts": [{"slots": ["silhouette"], "description_en": "Tall slender frame", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт"}],
    }
    albus_card = RegistryItem(
        "placeholder", IllustrationRegistryKind.DESIGN, "card:ent-albus:human:adult", "ent-albus",
        p0, False, canonical_sha(albus_card_pay), albus_card_pay,
    )

    seen_prompts: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            b_early, b_late = data["blocks"][0], data["blocks"][2]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(
                    IllustrationCandidateEventV2DTO(
                        "ev-early", "Ранний эпизод", "Незнакомец идёт по переулку.", "Начало сцены.", "entry",
                        TextEvidenceDTO(b_early["block_id"], b_early["text"], "A hooded stranger walked", 1),
                        (TextEvidenceDTO(b_early["block_id"], b_early["text"], "hooded stranger", 1),),
                        (), b_early["block_id"],
                    ),
                    IllustrationCandidateEventV2DTO(
                        "ev-late", "Поздний эпизод", "Незнакомец поднимает фонарь.", "Кульминация сцены.", "action",
                        TextEvidenceDTO(b_late["block_id"], b_late["text"], "The hooded stranger lifted a brass lantern", 1),
                        (TextEvidenceDTO(b_late["block_id"], b_late["text"], "hooded stranger", 1),),
                        (), b_late["block_id"],
                    ),
                ),
                zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cids = tuple(c["candidate_id"] for c in data["candidates"])
            return IllustrationSelectionResponse(
                selected_candidate_ids=cids,
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(cid, "Ключевой кадр") for cid in cids),
            )
        seen_prompts.append(data)
        if "A hooded stranger walked" in data["action_evidence"][0]:
            return _chapter_prompt_v2(
                req,
                "Subject 1 stands on the stone pavement",
                caption_en="A hooded stranger walks down the stone lane",
            )
        return _chapter_prompt_v2(
            req,
            "Subject 1 stands on the stone pavement",
            caption_en="Albus lifts a brass lantern on the pavement",
        )

    harness = _seed_book_with_registry(
        tmp_path, sections_spec=sections, registry_items_spec=[albus_ent, albus_card],
        handler=_handler, book_id="book-mr4-variant-cap",
    )
    # Set pronunciation_variant="uk" in the book's active BookConditions (same conditions_id so snapshot matches).
    from sqlalchemy import update
    from linguary.adapters.db.models import BookConditionsRow

    with harness.uow._session_factory() as session:
        row = session.get(BookConditionsRow, "33333333-3333-4333-8333-333333333333")
        assert row is not None
        uk_payload = {
            **row.payload_json,
            "pronunciation_help_enabled": True,
            "pronunciation_variant": "uk",
            "pronunciation_versions": {"selection_policy": 1, "form_rules": 1, "source": "en_UK"},
        }
        session.execute(
            update(BookConditionsRow)
            .where(BookConditionsRow.id == row.id)
            .values(payload_json=uk_payload)
        )
        session.commit()
    await _drain_chapter_tasks(harness)

    by_action = {p["action_evidence"][0]: p for p in seen_prompts}
    early_p = by_action["A hooded stranger walked"]
    late_p = by_action["The hooded stranger lifted a brass lantern"]
    # Before introduction: caption_name is spoiler-free ("hooded stranger"), no leak of "Albus" outside forbidden_caption_names.
    assert early_p["source_variant"] == "uk"
    assert early_p["participants"]["Subject 1"]["source_name"] == "hooded stranger"
    assert early_p["participants"]["Subject 1"]["caption_name"] == "hooded stranger"
    assert early_p["forbidden_caption_names"] == ["Albus"]
    assert "scene_summary" not in early_p
    assert "prior_environment_context" not in early_p
    assert "Albus" not in json.dumps(
        {k: v for k, v in early_p.items() if k != "forbidden_caption_names"}
    )
    # After introduction: source_name stays surface mention ("hooded stranger"), caption_name is "Albus".
    assert late_p["source_variant"] == "uk"
    assert late_p["participants"]["Subject 1"]["source_name"] == "hooded stranger"
    assert late_p["participants"]["Subject 1"]["caption_name"] == "Albus"
    assert "forbidden_caption_names" not in late_p
    # caption_name MUST NOT leak into prompt_en (only appears in caption_en).
    with harness.uow.read_transaction() as tx:
        ch = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0")[0]
        assert ch.payload is not None
        late_moment = ch.payload["moments"][1]
        assert "Albus" not in late_moment["prompt_en"]
        assert "Albus" in late_moment["caption_en"]

    # 3. Fallback to detect_english_variant(document.source_language) when pronunciation_variant is None,
    #    and PROMPT.input_sha256 changes with source_variant / caption_name.
    from linguary.application.illustration_chapter import _build_prompt_scope_spec, _resolve_source_variant

    with harness.uow.transaction() as tx:
        cond = tx.work.latest_conditions(harness.book_id)
        assert cond is not None
        no_pron_payload = {
            k: v for k, v in thaw(cond.payload).items()
            if k not in {"pronunciation_help_enabled", "pronunciation_variant", "pronunciation_versions"}
        }
        tx.work.add_conditions(
            BookConditions(
                id="55555555-5555-4555-8555-555555555555",
                book_id=harness.book_id,
                revision=3,
                payload=no_pron_payload,
                created_at=datetime(2026, 11, 3, tzinfo=UTC),
            )
        )
        assert _resolve_source_variant(tx, harness.book_id, replace(harness.document, source_language="en-US")) == "us"
        assert _resolve_source_variant(tx, harness.book_id, replace(harness.document, source_language="en-GB")) == "uk"
        assert _resolve_source_variant(tx, harness.book_id, replace(harness.document, source_language="en")) is None
        rev = tx.illustrations.get_head(harness.book_id).settings_revision
        assert rev is not None

    dummy_card = SelectedMomentCard(
        "c1", "sec-0", "sec-0:scene:0", "T", "E", "S", "R", "action", p2,
        (), "b-2", ("hooded stranger",), (), "b-0", "b-2",
    )
    app_char = IllustrationAppearance("ent-albus", "Альбус", "Альбус", "Tall slender frame.", name_en="hooded stranger")
    s_none = _build_prompt_scope_spec(
        section_id="sec-0", section_order=0, section_title="Ch 1", scope_key="p:1", moment_card=dummy_card,
        characters=[app_char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        anchor_quotes=["The hooded stranger lifted a brass lantern"], revision=rev, route_id="r1",
    )
    s_cap = _build_prompt_scope_spec(
        section_id="sec-0", section_order=0, section_title="Ch 1", scope_key="p:1", moment_card=dummy_card,
        characters=[app_char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        anchor_quotes=["The hooded stranger lifted a brass lantern"],
        caption_names={"ent-albus": "Albus"}, revision=rev, route_id="r1",
    )
    s_uk = _build_prompt_scope_spec(
        section_id="sec-0", section_order=0, section_title="Ch 1", scope_key="p:1", moment_card=dummy_card,
        characters=[app_char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        anchor_quotes=["The hooded stranger lifted a brass lantern"],
        caption_names={"ent-albus": "Albus"}, source_variant="uk", revision=rev, route_id="r1",
    )
    s_us = _build_prompt_scope_spec(
        section_id="sec-0", section_order=0, section_title="Ch 1", scope_key="p:1", moment_card=dummy_card,
        characters=[app_char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        anchor_quotes=["The hooded stranger lifted a brass lantern"],
        caption_names={"ent-albus": "Albus"}, source_variant="us", revision=rev, route_id="r1",
    )
    assert len({s_none.input_sha256, s_cap.input_sha256, s_uk.input_sha256, s_us.input_sha256}) == 4


def test_mr4_insert_after_dialogue_lead_in_adjustment_and_gap_safety() -> None:
    """MR 4: dialogue lead-in shifts stay strictly within [last_evidence_pos, scene_end_pos],
    skip consecutive lead-ins, ignore completed dialogue tags, and preserve gap / avoid collisions."""
    from linguary.application.illustration_chapter import _adjust_insert_after_block_id
    from linguary.application.illustration_validation import resolve_insert_after_block_id

    blocks = (
        ("b-0", "Alice entered the quiet stone hall."),
        ("b-1", "She stopped by the doorway and whispered:"),
        ("b-2", "'Can anyone hear me?'"),
        ("b-3", "Bob leaned closer and asked softly."),
        ("b-4", "Clara stepped forward and added:"),
        ("b-5", '"We should leave at once."'),
        ("b-6", '"Go away," Bob said.'),
        ("b-7", '"Never!" Clara shouted.'),
        ("b-8", "Alice read the final note:"),
        ("b-9", '"Meet at dawn."'),
    )
    sec = DocumentSection(
        id="sec-0",
        document_id="doc-ins",
        order=0,
        title="Chapter 1",
        source_resource_path="Text/ch1.xhtml",
        blocks=tuple(
            DocumentBlock(
                id=bid, section_id="sec-0", type=BlockType.PARAGRAPH, order=idx, text=txt,
                source_reference=SourceReference("Text/ch1.xhtml", f"p[{idx}]"), support_status=SupportStatus.SUPPORTED,
            )
            for idx, (bid, txt) in enumerate(blocks)
        ),
    )

    def _anchor(bid: str, quote: str) -> tuple[SourceAnchor, ...]:
        txt = dict(blocks)[bid]
        start = txt.index(quote)
        return (SourceAnchor(block_id=bid, start=start, end=start + len(quote), quote=quote),)

    # (a) cand_pos > last_evidence_pos on ":" shifts UP to b-0 (not below last_evidence_pos=0).
    a0 = _anchor("b-0", "Alice entered")
    adj_up = _adjust_insert_after_block_id("b-1", anchors=a0, scene_end_block_id="b-5", section=sec)
    assert adj_up == "b-0"
    assert resolve_insert_after_block_id(adj_up, anchors=a0, scene_end_block_id="b-5", section=sec) == "b-0"

    # (a2) Consecutive lead-ins: b-4 (":") and b-3 (speech verb before normal? wait: make b-3 before speech or ":").
    # Test with consecutive colons: b-3="Bob said:", b-4="Clara added:", b-2="Normal." -> skips b-3, lands on b-2!
    sec_consec = replace(
        sec,
        blocks=tuple(
            replace(b, text="Bob turned and said:") if b.id == "b-3" else b
            for b in sec.blocks
        ),
    )
    a2 = _anchor("b-2", "'Can anyone hear me?'")
    assert _adjust_insert_after_block_id("b-4", anchors=a2, scene_end_block_id="b-5", section=sec_consec) == "b-2"

    # (b) cand_pos == last_evidence_pos on ":" with cand_pos + 1 <= scene_end_pos shifts DOWN by 1 (after reply b-2).
    a1 = _anchor("b-1", "She stopped")
    adj_down = _adjust_insert_after_block_id("b-1", anchors=a1, scene_end_block_id="b-5", section=sec)
    assert adj_down == "b-2"
    assert resolve_insert_after_block_id(adj_down, anchors=a1, scene_end_block_id="b-5", section=sec) == "b-2"

    # (b2) Speech verb ending in "." immediately before direct speech shifts DOWN by 1.
    sec_verb = replace(
        sec,
        blocks=tuple(
            replace(b, text='"Come here," she answered.') if b.id == "b-4" else b
            for b in sec.blocks
        ),
    )
    a3 = _anchor("b-3", "Bob leaned closer")
    assert _adjust_insert_after_block_id("b-3", anchors=a3, scene_end_block_id="b-5", section=sec_verb) == "b-4"

    # (c) cand_pos == last_evidence_pos == scene_end_pos MUST NOT cross scene_end_pos!
    a8 = _anchor("b-8", "Alice read")
    assert _adjust_insert_after_block_id("b-8", anchors=a8, scene_end_block_id="b-8", section=sec) == "b-8"

    # (d) Completed dialogue turns (including titles with dots and multi-sentence single-quoted lines)
    #     are NOT treated as lead-ins, while genuine lead-ins with titles / plural possessives ARE shifted.
    from linguary.application.illustration_chapter import _is_dialogue_lead_in_block

    a6 = _anchor("b-6", "Bob said")
    assert _adjust_insert_after_block_id("b-6", anchors=a6, scene_end_block_id="b-9", section=sec) == "b-6"

    def _pair_blocks(lead: str, reply: str = "‘Listen closely.’") -> tuple[DocumentBlock, DocumentBlock]:
        return (
            DocumentBlock("p-0", "sec-0", BlockType.PARAGRAPH, 0, lead, SourceReference("Text/ch1.xhtml", "p[0]"), SupportStatus.SUPPORTED),
            DocumentBlock("p-1", "sec-0", BlockType.PARAGRAPH, 1, reply, SourceReference("Text/ch1.xhtml", "p[1]"), SupportStatus.SUPPORTED),
        )

    for completed_turn in (
        '"Go away," Mr. Dursley said.',
        '"Wait," Mrs. Dursley whispered.',
        '"Come in," Dr. Watson asked.',
        '‘Go away,’ Mr. Dursley said.',
        '‘Oh no! What now?’ Harry asked.',
        '‘Go away! Don’t come back,’ Bob said.',
        '‘Go away! Don’t come back’, Bob said.',
        '‘Wait... what?’ Harry asked.',
        "'Oh no! What now?' Harry asked.",
        '"Yes," J. K. Smith replied.',
    ):
        assert _is_dialogue_lead_in_block(_pair_blocks(completed_turn), 0) is False, completed_turn

    for genuine_lead_in in (
        "The Dursleys’ neighbour whispered.",
        "The Dursleys' neighbour whispered.",
        "Mr. Dursley whispered.",
        "Alice didn’t hesitate. Dr. Watson spoke softly.",
    ):
        assert _is_dialogue_lead_in_block(_pair_blocks(genuine_lead_in), 0) is True, genuine_lead_in

    # (e) Collision & min_block_gap protection: never shifts into occupied position or breaks min_block_gap!
    assert _adjust_insert_after_block_id(
        "b-1", anchors=a1, scene_end_block_id="b-5", section=sec, occupied_positions={2}, min_block_gap=0,
    ) == "b-1"
    assert _adjust_insert_after_block_id(
        "b-1", anchors=a1, scene_end_block_id="b-5", section=sec, occupied_positions={3}, min_block_gap=2,
    ) == "b-1"
    assert _adjust_insert_after_block_id(
        "b-1", anchors=a1, scene_end_block_id="b-5", section=sec, occupied_positions={5}, min_block_gap=2,
    ) == "b-2"


async def test_mr4_anchored_rendering_uses_effective_min_block_gap_and_adjusts_insert_after(
    tmp_path: Path,
) -> None:
    """MR 4: _advance_anchored_chapter_rendering enforces effective_min_block_gap on shortlist fallback
    and shifts dialogue lead-in insert_after_block_id strictly inside [last_evidence_pos, scene_end_pos]."""
    from linguary.application.illustration_selection import effective_min_block_gap
    from linguary.domain.book_conditions import thaw

    # 60 blocks across 6 scenes with max_per_chapter=5 -> target_cap=5, effective_min_block_gap(60, 5)=3!
    blocks_spec = [
        (f"b-{i}", f"Alice walked past pillar {i} and whispered:" if i == 5 else (f"'Look at pillar {i}!' Bob cried." if i == 6 else f"Alice walked past pillar {i} quietly."))
        for i in range(60)
    ]
    sections_spec = [("sec-0", "Long Chapter", 0, blocks_spec)]
    alice_ent, alice_card = _anchored_character_items(_entity_item("ent-alice", "Alice"), sections_spec)
    # Give Alice a resolvable appearance, while leaving "Ghost" unresolvable so winner at b-20 fails and promotes from shortlist!
    fail_b20 = {"done": False}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            events = []
            for blk in data["blocks"]:
                idx = int(str(blk["block_id"]).split("-", 1)[1])
                if idx in {5, 10, 20, 12, 30}:
                    events.append(
                        IllustrationCandidateEventV2DTO(
                            f"ev-{idx}", f"Эпизод {idx}", f"Алиса проходит мимо колонны {idx}.",
                            f"Значимость {idx}.", f"kind-{idx}",
                            TextEvidenceDTO(blk["block_id"], blk["text"], f"Alice walked past pillar {idx}", 1),
                            (TextEvidenceDTO(blk["block_id"], blk["text"], "Alice", 1),),
                            (), blk["block_id"],
                        )
                    )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=tuple(events),
                zero_reason_ru=None if events else "Пусто",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            # Deterministic: pick winners at b-5, b-10, b-20 by event_position_key ordering (positions 5, 10, 20).
            # Shortlist receives b-12 (dist 2 < gap 3 from b-10!) and b-30 (dist >= 3).
            ordered = sorted(data["candidates"], key=lambda c: c["event_position_key"])
            pick = [ordered[0]["candidate_id"], ordered[1]["candidate_id"], ordered[3]["candidate_id"]]
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(pick),
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(cid, "Кадр") for cid in pick),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        if "pillar 20" in data["action_evidence"][0] and not fail_b20["done"]:
            # Return invalid Cyrillic across repairs so b-20 fails PROMPT and triggers shortlist promotion!
            return IllustrationPromptV2Response("Кириллица", "Кириллица", "Кириллица", "Кириллица", "Кириллица", caption_en="Bad")
        return _chapter_prompt_v2(req, "Subject 1 walks along the stone pillars", caption_en="Alice walks past the stone pillars")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections_spec,
        registry_items_spec=[alice_ent, alice_card],
        handler=_handler,
        max_per_chapter=5,
        policy=IllustrationPolicy(max_repair_turns=0, max_calls_per_scope_activation=1),
        book_id="book-mr4-ch-gap-and-shift",
    )
    # Give sec-0 6 scenes (10 blocks each) in NARRATIVE so effective_chapter_illustration_cap(5, 60, 6) == 5 and gap == 3!
    assert effective_min_block_gap(60, 5) == 3
    with harness.uow.transaction() as tx:
        sec0 = harness.document.ordered_sections[0]
        cond = tx.work.latest_conditions(harness.book_id)
        assert cond is not None
        cond_payload = thaw(cond.payload)
        ctx_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND),
            reader_level="b1",
        )
        narrative = NarrativeAnalysisResponse(
            translation_instructions="Сохранять ритм.",
            chapter_summary="Alice walks past sixty stone pillars.",
            glossary_candidates=(),
            context_facts=(),
            scenes=tuple(
                QuotedSceneResponse(
                    start_block_id=f"b-{s * 10}",
                    end_block_id=f"b-{s * 10 + 9}",
                    summary=f"Сцена {s}.",
                    location="Зал",
                    participants=("Alice",),
                    visual_facts=(),
                    visual_assumptions=(),
                    continues_previous_scene=False,
                )
                for s in range(6)
            ),
        )
        encoded = encode_pass(narrative)
        encoded["input_suggestions"] = []
        encoded["input_context"] = {
            "schema_version": 1, "sequential_analysis": False, "parallel_batch": False,
            "seed_active": False, "user_decisions": [], "nonbinding_suggestions": [],
            "prompts_version": int(cond_payload["versions"]["prompts"]),
        }
        in_sha = ctx_builder.narrative_input_sha256(
            harness.document, sec0, (), (), (),
            model_dependencies=_pass_model_dependencies(cond_payload),
            max_fragment_blocks=narrative_max_fragment_blocks_for(cond_payload["llm_parameters"]),
        )
        tx.analyses.save_pass(
            AnalysisPassResult(
                id="pass-sec-0",
                book_id=harness.book_id,
                section_id="sec-0",
                pass_kind=AnalysisPassKind.NARRATIVE,
                scope_key="",
                input_sha256=in_sha,
                output_sha256=canonical_sha(encoded),
                conditions_id=cond.id,
                attempt_id=None,
                payload=encoded,
            )
        )
        # Re-seal manifest + start fresh generation on the 6-scene snapshot.
        from linguary.application.illustrations import revoke_active_in_transaction
        head = tx.illustrations.get_head(harness.book_id)
        snap = harness.source.snapshot(tx, harness.book_id)
        reg_items, _ = tx.illustrations.query_registry_items(harness.generation_id)
        old_gen = tx.illustrations.get_generation(harness.book_id, harness.generation_id)
        assert head.settings_id is not None and snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None and old_gen is not None and old_gen.registry_sha256 is not None
        revoke_active_in_transaction(tx, harness.book_id, reason_code="force_new")
        gen2, _ = tx.illustrations.create_or_get_generation(
            harness.book_id, settings_id=head.settings_id, request_key="req-mr4-6scenes",
            source_sha256=snap.source_sha256, source_authority=snap.source_authority or {},
            requested_sections=snap.content_section_ids,
        )
        gen2 = tx.illustrations.seal_manifest(harness.book_id, gen2.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        tx.illustrations.upsert_registry_items(gen2.id, [replace(it, generation_id=gen2.id) for it in reg_items])
        gen2 = tx.illustrations.seal_registry(harness.book_id, gen2.id, registry_sha256=old_gen.registry_sha256)
        gen2 = tx.illustrations.update_generation_state(harness.book_id, gen2.id, state=IllustrationGenerationState.QUEUED, reason_code=None)
        harness.generation_id = gen2.id
        harness.chapter.plan_chapter_scopes(tx, gen2, snap)

    await _drain_chapter_tasks(harness)

    with harness.uow.read_transaction() as tx:
        ch = tx.illustrations.list_scopes(harness.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0")[0]
        assert ch.state is IllustrationScopeState.ACCEPTED and ch.payload is not None
        moments = ch.payload["moments"]
        assert len(moments) == 3
        # b-5 ended with ":" before direct speech b-6 -> shifted DOWN to b-6!
        # b-20 failed -> shortlist b-12 (|12-10|=2 < gap 3) SKIPPED, b-30 PROMOTED!
        assert [m["insert_after_block_id"] for m in moments] == ["b-6", "b-10", "b-30"]


async def test_mri1_chapter_pipeline_deserializes_jump_delta_and_survives_standalone_none_family(
    tmp_path: Path,
) -> None:
    """MR I1 chapter E2E: delta_years on TIME_JUMP_FORM_KEY infers child and transfers indelible traits
    without leaking infant card/blankets, while standalone non-jump family=None preserves prior card/facts."""
    from linguary.domain.illustration_appearance import (
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        build_form_key,
    )

    fk_inf = build_form_key("human", "baby", "infant")
    fk_adult = build_form_key("human", "man", "adult")
    fk_giant = build_form_key(None, "giant", None)
    sections = [
        ("sec-0", "Ch 1", 0, [("b-0", "Alice slept in blankets while Bram stood tall with a tangled beard.")]),
        ("sec-1", "Ch 2", 1, [("b-1", "Alice wore round taped glasses beside sleeping Bram.")]),
    ]

    alice_ent, alice_base_card = _anchored_character_items(_entity_item("ent-alice", "Alice"), sections)
    alice_ent_pay = {
        **alice_ent.raw_payload(),
        "forms": [
            {"form_key": fk_inf, "family": "human", "age_band": "infant", "form_class_en": "baby", "known_at_position_key": format_position_key(0, 0, 5)},
            {"form_key": TIME_JUMP_FORM_KEY, "family": None, "age_band": None, "form_class_en": "time jump", "known_at_position_key": format_position_key(1, 0, 0), "delta_years": 10},
            {"form_key": LEGACY_HUMAN_FORM_KEY, "family": "human", "age_band": None, "form_class_en": "girl", "known_at_position_key": format_position_key(1, 0, 5)},
        ],
    }
    alice_card_pay = {
        **alice_base_card.raw_payload(),
        "form_key": fk_inf,
        "age_band": "infant",
        "form_class_en": "baby",
        "design_cutoff_position_key": format_position_key(0, 0, 5),
        "visual_anchor_en": "Compact infant frame.",
        "parts": [
            {"slots": ["silhouette"], "description_en": "Compact infant frame", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Младенец"},
        ],
    }
    alice_ent = replace(alice_ent, payload=alice_ent_pay, payload_sha256=canonical_sha(alice_ent_pay))
    alice_card = replace(
        alice_base_card,
        item_key=f"card:ent-alice:{fk_inf}",
        position_key=format_position_key(0, 0, 5),
        payload=alice_card_pay,
        payload_sha256=canonical_sha(alice_card_pay),
    )

    bram_ent, bram_base_card = _anchored_character_items(_entity_item("ent-bram", "Bram"), sections)
    bram_ent_pay = {
        **bram_ent.raw_payload(),
        "forms": [
            {"form_key": fk_adult, "family": "human", "age_band": "adult", "form_class_en": "man", "known_at_position_key": format_position_key(0, 0, 20)},
            # Warm-run persisted standalone non-jump family=None ("giant") at Ch 2:
            {"form_key": fk_giant, "family": None, "age_band": None, "form_class_en": "giant", "known_at_position_key": format_position_key(1, 0, 25)},
        ],
    }
    bram_card_pay = {
        **bram_base_card.raw_payload(),
        "form_key": fk_adult,
        "age_band": "adult",
        "form_class_en": "man",
        "design_cutoff_position_key": format_position_key(0, 0, 20),
        "visual_anchor_en": "Huge broad-shouldered frame, Long tangled black beard.",
        "parts": [
            {"slots": ["silhouette"], "description_en": "Huge broad-shouldered frame", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Великан"},
            {"slots": ["hair"], "description_en": "Long tangled black beard", "origin": "source_fact", "fact_ids": ["f-bram-beard"], "assumption_ru": None},
        ],
    }
    bram_ent = replace(bram_ent, payload=bram_ent_pay, payload_sha256=canonical_sha(bram_ent_pay))
    bram_card = replace(
        bram_base_card,
        item_key=f"card:ent-bram:{fk_adult}",
        position_key=format_position_key(0, 0, 20),
        payload=bram_card_pay,
        payload_sha256=canonical_sha(bram_card_pay),
    )

    def _f(fid: str, eid: str, sec: int, pos: int, slot: str, desc_en: str, fk: str | None) -> RegistryItem:
        base = _anchored_fact_item(
            _fact_item(fid, eid, section_order=sec, char_start=pos, temporal_scope="permanent", desc_ru="Черта", desc_en=desc_en),
            slot,
        )
        pay = {**base.raw_payload(), "form_key": fk, "extract_rules_version": 3}
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    def _pair_handler(req: LLMRequest[Any], _attempt: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id=f"ev-{blk['block_id']}", title_ru="Кадр", event_ru="Сцена.", significance_ru="Ключ", event_kind="action",
                    action=TextEvidenceDTO(blk["block_id"], blk["text"], blk["text"], 1),
                    participants=(
                        TextEvidenceDTO(blk["block_id"], blk["text"], "Alice", 1),
                        TextEvidenceDTO(blk["block_id"], blk["text"], "Bram", 1),
                    ),
                    location_names=(), insert_after_block_id=blk["block_id"],
                ),),
                zero_reason_ru=None, covered_source_unit_ids=(str(blk["source_unit_id"]),), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(selected_candidate_ids=(cid,), selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Выбор"),))
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        return IllustrationPromptV2Response("Subject 1 stands near Subject 2", "Centered", "Room", "Medium shot", "Ink", caption_en="Alice stands beside Bram")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            alice_ent, alice_card,
            bram_ent, bram_card,
            _f("f-swaddle", "ent-alice", 0, 1, "upper", "Wrapped in blankets", fk_inf),
            _f("f-hair", "ent-alice", 0, 2, "hair", "Jet-black hair", fk_inf),
            _f("f-scar", "ent-alice", 0, 3, "mark", "Lightning scar on forehead", fk_inf),
            _f("f-glasses", "ent-alice", 1, 10, "accessory", "Round taped glasses", LEGACY_HUMAN_FORM_KEY),
            _f("f-bram-beard", "ent-bram", 0, 20, "hair", "Long tangled black beard", fk_adult),
        ],
        handler=_pair_handler,
        book_id="book-mri1-chapter-e2e",
    )
    await _drain_chapter_tasks(harness)
    m = _fact_test_moment(harness, "sec-1")
    prompt = m["prompt_en"]
    assert "Subject 1 (girl, child): Jet-black hair, Round taped glasses, Lightning scar on forehead." in prompt
    assert "Wrapped in blankets" not in prompt
    assert "Compact infant frame" not in prompt
    assert "Subject 2 (man, adult): Huge broad-shouldered frame, Long tangled black beard." in prompt


async def test_mri2_extract_prompt_chapter_scoped_headwear_and_knobbly_knees_control(
    tmp_path: Path,
) -> None:
    """MR I2: EXTRACT removes uniform from permanent and scopes fitting/formal/nightwear/generic uniform to episodic;
    non-permanent headwear expires at chapter boundary while persisting within the same chapter;
    compose_monochrome_prompt suppresses bare knees when lower is covered and preserves them for empty/shorts/skirt/kilt/tunic."""
    from linguary.application.illustration_validation import IllustrationAppearancePart
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.illustration_appearance import build_form_key

    # 1. EXTRACT prompt instructions: no "униформа" in permanent, situational outfits in episodic, book-neutral.
    extract_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "униформа" not in extract_instr
    assert "пижама" in extract_instr
    assert "примерка формы" in extract_instr and "парадный костюм" in extract_instr
    assert "родовое описание школьной/рабочей формы" in extract_instr
    assert "разовый headwear" in extract_instr and "коллективное описание" in extract_instr
    assert len(extract_instr.encode("utf-8")) <= 1850
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Smeltings", "Гарри", "Хогвартс", "Дурсль", "Дадли"):
        assert forbidden not in extract_instr

    # 2. Direct compose_monochrome_prompt tests for knobbly knees suppression & preservation.
    knees_part = IllustrationAppearancePart(("silhouette",), "Knobbly knees", "source_fact", ("f-knees",))
    build_part = IllustrationAppearancePart(("silhouette",), "Small and skinny", "source_fact", ("f-build",))

    def _app_with_lower(lower_desc: str | None, *, slots: tuple[str, ...] = ("lower",)) -> IllustrationAppearance:
        parts = [build_part, knees_part]
        desc_bits = ["Small and skinny", "Knobbly knees"]
        if lower_desc is not None:
            parts.append(IllustrationAppearancePart(slots, lower_desc, "source_fact", ("f-low",)))
            desc_bits.append(lower_desc)
        return IllustrationAppearance(
            entity_id="ent-boy", name_ru="Мальчик", description_ru="Мальчик",
            description_en=", ".join(desc_bits) + ".",
            name_en="Leo", form_label="human: boy, child", parts=tuple(parts),
        )

    # Covered lower garments suppress knobbly knees cleanly (both IllustrationAppearance and dict, verbatim & v1).
    for covered_desc, slots in (
        ("Wears baggy old clothes", ("upper", "lower")),
        ("Dark wool trousers", ("lower",)),
        ("Black school robe", ("upper", "lower")),
    ):
        app = _app_with_lower(covered_desc, slots=slots)
        for item in (app, app.to_dict()):
            p_v2 = compose_monochrome_prompt("Subject 1 stands in the hall.", [item], verbatim_appearances=True)
            assert "Knobbly knees" not in p_v2 and "knobbly knees" not in p_v2.casefold(), covered_desc
            assert f"Small and skinny, {covered_desc}." in p_v2, p_v2
        p_v1 = compose_monochrome_prompt("Leo stands in the hall.", [app], verbatim_appearances=False)
        assert "knobbly knees" not in p_v1.casefold() and covered_desc in p_v1

    # Leading bare knees clause with period or comma also strips without stray punctuation.
    leading_app = IllustrationAppearance(
        entity_id="ent-boy", name_ru="Мальчик", description_ru="Мальчик",
        description_en="Knobbly knees, Dark wool trousers.",
        name_en="Leo", form_label="human: boy, child",
        parts=(knees_part, IllustrationAppearancePart(("lower",), "Dark wool trousers", "source_fact", ("f-low",))),
    )
    p_lead = compose_monochrome_prompt("Subject 1 stands.", [leading_app], verbatim_appearances=True)
    assert "Subject 1 (boy, child): Dark wool trousers." in p_lead

    # Empty lower OR open-knee lower garments (shorts, skirt, kilt, tunic) preserve knobbly knees.
    for open_desc in (None, "Grey shorts", "Pleated wool skirt", "Tartan kilt", "Short linen tunic"):
        app = _app_with_lower(open_desc)
        p = compose_monochrome_prompt("Subject 1 stands in the hall.", [app], verbatim_appearances=True)
        assert "Knobbly knees" in p, open_desc

    # 3. End-to-end chapter test:
    #    - Confirmed state_change headwear persists across scenes in Ch 0, expires in Ch 1, while permanent headwear persists.
    #    - Knobbly knees is preserved when lower is empty (Ch 0), suppressed + passes validate_moment when lower is baggy clothes (Ch 1),
    #      and reappears when lower is shorts (Ch 2)!
    fk_child = build_form_key("human", "boy", "child")
    sections = [
        (
            "sec-0", "Chapter 1", 0,
            [
                ("b-0", "Leo tried on a straw boater hat in the parlour while Bram wore a dark turban."),
                ("b-1", "Leo stepped into the garden beside Bram under the oak tree."),
            ],
        ),
        ("sec-1", "Chapter 2", 1, [("b-2", "Leo stood in the hallway next to Bram in baggy old clothes.")]),
        ("sec-2", "Chapter 3", 2, [("b-3", "Leo ran across the lawn in grey shorts beside Bram.")]),
    ]
    leo_ent, leo_base = _anchored_character_items(_entity_item("ent-leo", "Leo"), sections, appearance_en="Slender boy frame")
    leo_ent_pay = {**leo_ent.raw_payload(), "forms": [{**leo_ent.raw_payload()["forms"][0], "form_key": fk_child, "age_band": "child", "form_class_en": "boy"}]}
    leo_card_pay = {**leo_base.raw_payload(), "form_key": fk_child, "age_band": "child", "form_class_en": "boy"}
    leo_ent = replace(leo_ent, payload=leo_ent_pay, payload_sha256=canonical_sha(leo_ent_pay))
    leo_card = replace(leo_base, item_key=f"card:ent-leo:{fk_child}", payload=leo_card_pay, payload_sha256=canonical_sha(leo_card_pay))

    bram_ent, bram_card = _anchored_character_items(_entity_item("ent-bram", "Bram"), sections, appearance_en="Broad adult frame")

    def _fact_v4(
        fid: str, eid: str, sec: int, char: int, scope: str, slots: list[str], desc_en: str, fk: str,
    ) -> RegistryItem:
        base = _fact_item(fid, eid, section_order=sec, char_start=char, temporal_scope=scope, desc_ru="Деталь", desc_en=desc_en)
        pay = {
            **base.raw_payload(), "schema_version": 2, "slots": slots, "operation": "set",
            "known_at_position_key": base.position_key, "form_key": fk, "extract_rules_version": 4,
        }
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    def _mri2_handler(req: LLMRequest[Any], _attempt: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][-1]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id=f"ev-{blk['block_id']}", title_ru="Кадр", event_ru="Сцена.", significance_ru="Ключ", event_kind="action",
                    action=TextEvidenceDTO(blk["block_id"], blk["text"], blk["text"], 1),
                    participants=(
                        TextEvidenceDTO(blk["block_id"], blk["text"], "Leo", 1),
                        TextEvidenceDTO(blk["block_id"], blk["text"], "Bram", 1),
                    ),
                    location_names=(), insert_after_block_id=blk["block_id"],
                ),),
                zero_reason_ru=None, covered_source_unit_ids=tuple(str(b["source_unit_id"]) for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(selected_candidate_ids=(cid,), selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Выбор"),))
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        return IllustrationPromptV2Response("Subject 1 stands near Subject 2", "Centered", "Courtyard", "Medium shot", "Daylight", caption_en="Leo stands near Bram")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            leo_ent, leo_card, bram_ent, bram_card,
            _fact_v4("f-leo-build", "ent-leo", 0, 1, "permanent", ["silhouette"], "Small and skinny", fk_child),
            _fact_v4("f-leo-knees", "ent-leo", 0, 2, "permanent", ["silhouette"], "Knobbly knees", fk_child),
            _fact_v4("f-leo-hat", "ent-leo", 0, 3, "state_change", ["headwear"], "Straw boater hat", fk_child),
            _fact_v4("f-leo-crown", "ent-leo", 0, 4, "episodic", ["headwear"], "Paper crown", fk_child),
            _fact_v4("f-bram-turban", "ent-bram", 0, 5, "permanent", ["headwear"], "Wrapped dark turban", "human"),
            _fact_v4("f-leo-baggy", "ent-leo", 1, 1, "state_change", ["upper", "lower"], "Wears baggy old clothes", fk_child),
            _fact_v4("f-leo-shorts", "ent-leo", 2, 1, "state_change", ["lower"], "Grey shorts", fk_child),
        ],
        handler=_mri2_handler,
        book_id="book-mri2-e2e",
    )
    # Verify same-chapter cross-scene behavior directly: in Ch 0 Scene 1 (scene_start at block 1),
    # confirmed state_change headwear ("Straw boater hat") PERSISTS while episodic headwear ("Paper crown") EXPIRES!
    from linguary.application.illustration_chapter import _resolve_anchored_appearance

    with harness.uow.read_transaction() as tx:
        same_ch_next_scene_card = SelectedMomentCard(
            candidate_id="cand-same-ch", section_id="sec-0", scene_id="sec-0:scene:1",
            title_ru="Сад", event_ru="Сцена.", significance_ru="Ключ", reason_ru="Ключ",
            event_kind="action", anchors=(), participant_names=("Leo",), location_names=(),
            insert_after_block_id="b-1", scene_start_block_id="b-1", scene_end_block_id="b-1",
            event_position_key=format_position_key(0, 1, 20),
        )
        same_ch_app = _resolve_anchored_appearance(
            tx, harness.generation_id, {**leo_ent.raw_payload(), "participant_name": "Leo"},
            same_ch_next_scene_card, format_position_key(0, 1, 0), {},
        )
        assert "Straw boater hat" in same_ch_app.description_en
        assert "Paper crown" not in same_ch_app.description_en

    await _drain_chapter_tasks(harness)

    m0 = _fact_test_moment(harness, "sec-0")
    m1 = _fact_test_moment(harness, "sec-1")
    m2 = _fact_test_moment(harness, "sec-2")

    # Ch 0: episodic Paper crown (same scene b-0..b-1) overrides Straw boater hat, empty lower preserves Knobbly knees, Bram's permanent turban active.
    assert "Paper crown" in m0["prompt_en"]
    assert "Knobbly knees" in m0["prompt_en"]
    assert "Wrapped dark turban" in m0["prompt_en"]

    # Ch 1: BOTH episodic Paper crown and state_change Straw boater hat EXPIRED across chapter boundary;
    #       Bram's permanent turban PERSISTS; baggy old clothes suppresses Knobbly knees in prompt_en AND passes validate_moment cleanly!
    assert "Straw boater hat" not in m1["prompt_en"]
    assert "Paper crown" not in m1["prompt_en"]
    assert "Wrapped dark turban" in m1["prompt_en"]
    assert "Wears baggy old clothes" in m1["prompt_en"]
    assert "Knobbly knees" not in m1["prompt_en"]

    # Ch 2: grey shorts expose knees -> Knobbly knees reappears in prompt_en and passes validate_moment!
    assert "Grey shorts" in m2["prompt_en"]
    assert "Knobbly knees" in m2["prompt_en"]
    assert "Straw boater hat" not in m2["prompt_en"]
    assert "Wrapped dark turban" in m2["prompt_en"]


def test_mr_i3_directives_and_v2_instructions_4x3_diegetic_inscriptions_and_book_neutrality() -> None:
    """MR I3: style directives enforce 4:3 borderless layout, V2 prompts cover prior_environment_context, object descriptions, and diegetic inscriptions without book leakage."""
    from linguary.application.illustration_validation import (
        INK_WATERCOLOR_DIRECTIVE,
        MONOCHROME_INK_DIRECTIVE,
        find_monochrome_color_word,
        find_speech_bubble_term,
    )
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS

    expected_clause = (
        "4:3 landscape composition, edge-to-edge or soft vignette with no black border or "
        "rectangular frame, no captions or speech bubbles"
    )
    for directive in (MONOCHROME_INK_DIRECTIVE, INK_WATERCOLOR_DIRECTIVE):
        assert expected_clause in directive
        assert "no essential small lettering" not in directive
        assert find_speech_bubble_term(directive) is None
    assert find_monochrome_color_word(MONOCHROME_INK_DIRECTIVE, strict_palette=False) is None

    cand_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.CANDIDATES]
    assert "action.quote" in cand_instr and "action.evidence_text" in cand_instr
    assert "предмета" in cand_instr and "надписи" in cand_instr and "абзаце" in cand_instr

    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "prior_environment_context" in prompt_instr
    assert "камине" in prompt_instr and "lighting_en" in prompt_instr
    assert "диегетическая" in prompt_instr and "≤5 слов" in prompt_instr
    assert "водяные знаки" in prompt_instr
    assert "4:3" in prompt_instr and "hand-inked framing" in prompt_instr and "bordered frame" in prompt_instr

    combined = "\n".join(_V2_STAGE_INSTRUCTIONS.values())
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Dumbledore", "Hagrid", "Гарри", "Хогвартс", "Дурсль"):
        assert forbidden not in combined


def test_mr_i3_prior_environment_context_carry_over_guards_and_budget() -> None:
    """MR I3: prior_environment_context safely carries Ch3->Ch4 midnight storm and Ch4 scene[1]->scene[7] hearth fire while blocking Ch1->Ch2 location/timeskip and Ch4->Ch5 morning/daylight."""
    from linguary.application.illustration_chapter import (
        _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES,
        _resolve_prior_environment_context,
    )
    from linguary.application.illustration_source import (
        IllustrationSourceSnapshot,
        SectionManifestEntry,
    )
    from linguary.domain.content_plan import Scene

    def _entry(sec_id: str, order: int, scenes: tuple[Scene, ...], *, skipped: bool = False) -> SectionManifestEntry:
        return SectionManifestEntry(
            section_id=sec_id,
            order=order,
            title=f"Chapter {order + 1}",
            skipped=skipped,
            skip_reason="non_content_section" if skipped else None,
            block_digests={},
            scenes=scenes,
        )

    def _snap(*entries: SectionManifestEntry) -> IllustrationSourceSnapshot:
        return IllustrationSourceSnapshot(
            book_id="book-env",
            compatible=True,
            ready=True,
            reason_code=None,
            source_sha256="a" * 64,
            conditions_id="c1",
            conditions_revision=1,
            expected_chapters=sum(1 for e in entries if not e.skipped),
            ready_chapters=sum(1 for e in entries if not e.skipped),
            skipped_sections=sum(1 for e in entries if e.skipped),
            blocking_section_id=None,
            content_section_ids=tuple(e.section_id for e in entries if not e.skipped),
            manifest=None,
            manifest_sha256=None,
            source_authority=None,
            entries=entries,
        )

    # 1. Ch1 -> Ch2 blocked by location mismatch AND time jump.
    ch1 = _entry("ch1", 0, (Scene("ch1:s0", 0, "b0", "b0", "Ночью младенца оставляют на пороге.", "Липовая улица, у дома № 4"),))
    ch2 = _entry("ch2", 1, (Scene("ch2:s0", 0, "b1", "b1", "Спустя почти десять лет мальчик просыпается.", "Чулан под лестницей"),))
    ch2_same_house_diff_room = _entry("ch2b", 1, (Scene("ch2b:s0", 0, "b1", "b1", "Мальчик сидит за столом.", "Кухня в доме № 4"),))
    ch1_bedroom = _entry("ch1b", 0, (Scene("ch1b:s0", 0, "b0", "b0", "Ночью в спальне темно.", "Спальня в доме № 4"),))
    assert _resolve_prior_environment_context(_snap(ch1, ch2), ch2, "ch2", "ch2:s0", local_context_blocks=("Nearly ten years had passed.",)) is None
    assert _resolve_prior_environment_context(_snap(ch1_bedroom, ch2_same_house_diff_room), ch2_same_house_diff_room, "ch2b", "ch2b:s0") is None

    # 2. Ch3 -> Ch4 transfers midnight storm across skipped part divider when inflected location matches.
    ch3 = _entry("ch3", 2, (Scene("ch3:s0", 0, "b2", "b2", "В полночь бушует морской шторм, волны бьют о скалу, кто-то стучит в дверь.", "Хижина на скале в море"),))
    divider = _entry("part2", 3, (), skipped=True)
    ch4_scenes = (
        Scene("ch4:s0", 0, "b3", "b3", "Великан выбивает тяжёлую дверь и входит внутрь.", "Внутри хижины на скале"),
        Scene("ch4:s1", 1, "b4", "b4", "Гость достаёт свёрток. Он разжигает яркий огонь в камине и жарит сосиски.", "Хижина на скале"),
        Scene("ch4:s2", 2, "b5", "b5", "Гость вручает письмо и объясняет правила школы.", "Хижина на скале"),
        Scene("ch4:s3", 3, "b6", "b6", "Хозяин спорит о письмах, упоминая события десять лет назад.", "Хижина на скале"),
        Scene("ch4:s4", 4, "b7", "b7", "Гость говорит, что завтра утром они отправятся в город.", "Хижина на скале"),
        Scene("ch4:s5", 5, "b8", "b8", "Спор о прошлом родителей продолжается.", "Хижина на скале"),
        Scene("ch4:s6", 6, "b9", "b9", "Хозяин снова возмущается и перебивает гостя.", "Хижина на скале"),
        Scene("ch4:s7", 7, "b10", "b10", "Гость взмахивает зонтом в сторону мальчика.", "Хижина на скале"),
    )
    ch4 = _entry("ch4", 4, ch4_scenes)
    snap34 = _snap(ch3, divider, ch4)

    ctx_ch4_s0 = _resolve_prior_environment_context(
        snap34, ch4, "ch4", "ch4:s0",
        local_context_blocks=("BOOM. They knocked again. Leo jerked awake.",),
    )
    assert ctx_ch4_s0 is not None
    assert "полночь" in ctx_ch4_s0 and "шторм" in ctx_ch4_s0
    assert len(ctx_ch4_s0.encode("utf-8")) <= _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES

    # Ch4 scene[7] receives BOTH midnight storm from run start/Ch3 AND lit fireplace from scene[1] across dialogue scenes[2..6]!
    ctx_ch4_s7 = _resolve_prior_environment_context(snap34, ch4, "ch4", "ch4:s7")
    assert ctx_ch4_s7 is not None
    assert "шторм" in ctx_ch4_s7 and "камине" in ctx_ch4_s7
    assert "письмо" not in ctx_ch4_s7
    assert len(ctx_ch4_s7.encode("utf-8")) <= _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES

    # 3. Ch4 -> Ch5 blocked by waking/morning/daylight in local_context_blocks, scene_summary, or opening non-heading block.
    ch5 = _entry("ch5", 5, (Scene("ch5:s0", 0, "b11", "b13", "Мальчик слышит стук совы в окно.", "Хижина на скале"),))
    snap45 = _snap(ch4, ch5)
    for marker_block in (
        "Leo woke early the next morning.",
        "Although he could tell it was daylight, he kept his eyes shut.",
        "The hut was full of sunlight and quiet.",
        "The next day the storm had vanished.",
    ):
        assert _resolve_prior_environment_context(snap45, ch5, "ch5", "ch5:s0", local_context_blocks=(marker_block,)) is None, marker_block

    ch5_ru_morning = _entry("ch5r", 5, (Scene("ch5r:s0", 0, "b11", "b11", "Утром мальчик просыпается на полу.", "Хижина на скале"),))
    assert _resolve_prior_environment_context(_snap(ch4, ch5_ru_morning), ch5_ru_morning, "ch5r", "ch5r:s0") is None

    # Opening block after HEADING catches daylight even when action is several blocks later.
    ch5_blocks = (
        DocumentBlock("b11", "ch5", BlockType.HEADING, 0, "CHAPTER FIVE", SourceReference("c5.xhtml", "h1"), SupportStatus.SUPPORTED),
        DocumentBlock("b12", "ch5", BlockType.PARAGRAPH, 1, "Leo woke early and saw bright daylight through the window.", SourceReference("c5.xhtml", "p0"), SupportStatus.SUPPORTED),
        DocumentBlock("b13", "ch5", BlockType.PARAGRAPH, 2, "The giant slept quietly on the collapsed sofa.", SourceReference("c5.xhtml", "p1"), SupportStatus.SUPPORTED),
    )
    assert _resolve_prior_environment_context(
        snap45, ch5, "ch5", "ch5:s0",
        local_context_blocks=("The giant slept quietly on the collapsed sofa.",),
        section_blocks=ch5_blocks,
        block_order_by_id={b.id: i for i, b in enumerate(ch5_blocks)},
        action_block_idx=2,
    ) is None

    # 4. Location break (hut -> boat -> hut) stops run; intra-chapter morning stops night carry-over.
    break_ch = _entry(
        "ch-break", 6,
        (
            Scene("cb:s0", 0, "b0", "b0", "Ночью в хижине бушует шторм.", "Хижина на скале"),
            Scene("cb:s1", 1, "b1", "b1", "Герои плывут к берегу.", "Лодка в море"),
            Scene("cb:s2", 2, "b2", "b2", "Разговор в пустой комнате.", "Хижина на скале"),
        ),
    )
    assert _resolve_prior_environment_context(_snap(break_ch), break_ch, "ch-break", "cb:s2") is None

    morning_reset_ch = _entry(
        "ch-morn", 7,
        (
            Scene("cm:s0", 0, "b0", "b0", "Ночью в каменном зале темно и воет ветер.", "Каменный зал"),
            Scene("cm:s1", 1, "b1", "b1", "Утром солнечный свет заливает зал, герои просыпаются.", "Каменный зал"),
            Scene("cm:s2", 2, "b2", "b2", "Герои обсуждают карту на столе.", "Каменный зал"),
        ),
    )
    assert _resolve_prior_environment_context(_snap(morning_reset_ch), morning_reset_ch, "ch-morn", "cm:s1") is None
    ctx_cm_s2 = _resolve_prior_environment_context(_snap(morning_reset_ch), morning_reset_ch, "ch-morn", "cm:s2")
    assert ctx_cm_s2 is not None
    assert "солнечный" in ctx_cm_s2 and "Ночью" not in ctx_cm_s2

    # 5. Long cold-hearth scene[0] + later fire-lighting scene[1] stays <= 450 UTF-8 bytes and preserves the lit fire!
    long_cold_ch = _entry(
        "ch-long", 8,
        (
            Scene(
                "cl:s0", 0, "b0", "b0",
                "В полночь в бушующий шторм над морем " + ("очень длинное описание ветхой комнаты с сырыми стенами " * 5) + "и холодным камином.",
                "Хижина на скале",
            ),
            Scene("cl:s1", 1, "b1", "b1", "Гость разжигает яркий огонь в камине.", "Хижина на скале"),
            Scene("cl:s2", 2, "b2", "b2", "Герои разговаривают у стола.", "Хижина на скале"),
        ),
    )
    ctx_long = _resolve_prior_environment_context(_snap(long_cold_ch), long_cold_ch, "ch-long", "cl:s2")
    assert ctx_long is not None
    assert len(ctx_long.encode("utf-8")) <= _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES
    assert "разжигает яркий огонь в камине" in ctx_long
    assert "полночь" in ctx_long or "шторм" in ctx_long


async def test_mr_i3_prompt_prior_env_delivery_first_degradation_and_full_cache_invalidation(
    tmp_path: Path,
) -> None:
    """MR I3: end-to-end PROMPT delivery of prior_environment_context, first-to-degrade wire budget, and full PROMPT/CHAPTER cache invalidation."""
    from unittest.mock import patch

    from linguary.application.illustration_chapter import _build_prompt_scope_spec
    from linguary.application.illustration_context import IllustrationContext
    from linguary.application.illustration_validation import (
        MONOCHROME_INK_DIRECTIVE,
        _STYLE_DIRECTIVES,
    )
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.book_conditions import thaw
    from linguary.domain.illustrations import (
        ILLUSTRATION_STYLE_MONOCHROME_INK,
        IllustrationScope,
    )

    sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Leo listened to the midnight storm battering the hut.")]),
        (
            "sec-1",
            "Chapter 2",
            1,
            [
                ("b-1", "Bram stepped inside the hut from the storm."),
                ("b-2", "Bram lit a roaring fire in the hearth and cooked supper."),
                ("b-3", "Bram handed Leo an envelope across the room."),
                ("b-4", "Bram tapped the kettle while Leo watched closely."),
            ],
        ),
        (
            "sec-2",
            "Chapter 3",
            2,
            [("b-5", "Leo woke early the next morning. Daylight filled the hut while Bram slept.")],
        ),
    ]
    leo_ent, leo_card = _anchored_character_items(_entity_item("ent-leo", "Leo"), sections)
    bram_ent, bram_card = _anchored_character_items(_entity_item("ent-bram", "Bram"), sections)

    prompt_wire_by_sec: dict[str, dict[str, Any]] = {}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][-1]
            part = "Leo" if "Leo" in blk["text"] else "Bram"
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(blk, event_id=f"ev-{blk['block_id']}", action=blk["text"], participants=(part,)),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            # Select last scene's candidate in sec-1 (ev-b-4) so we exercise scene[1] -> scene[3] carry-over!
            cands = data["candidates"]
            chosen = next((c["candidate_id"] for c in cands if c["scene_id"].endswith(":3")), cands[-1]["candidate_id"])
            return IllustrationSelectionResponse(
                selected_candidate_ids=(chosen,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(chosen, "Ключевой момент"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        ev_text = data["action_evidence"][0]
        sec_tag = "sec-0" if "midnight storm" in ev_text else ("sec-1" if "kettle" in ev_text else "sec-2")
        prompt_wire_by_sec[sec_tag] = data
        return _chapter_prompt_v2(req, "Subject 1 stands inside the stone hut.")

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[leo_ent, leo_card, bram_ent, bram_card],
        handler=_handler,
        max_per_chapter=1,
        book_id="book-mri3-e2e",
    )

    # Replace synthetic single-scene narratives with realistic multi-scene narratives (Ch3->Ch4 storm + scene[1] hearth + Ch4->Ch5 daylight).
    scene_plans = {
        "sec-0": (
            QuotedSceneResponse("b-0", "b-0", "В полночь над морем бушует шторм, ветер сотрясает хижину.", "Хижина на скале в море", ("Leo",), (), (), False),
        ),
        "sec-1": (
            QuotedSceneResponse("b-1", "b-1", "Гость выбивает дверь и входит внутрь.", "Внутри хижины на скале", ("Bram",), (), (), False),
            QuotedSceneResponse("b-2", "b-2", "Гость разжигает яркий огонь в камине.", "Хижина на скале", ("Bram",), (), (), False),
            QuotedSceneResponse("b-3", "b-3", "Гость передаёт письмо и рассказывает новости.", "Хижина на скале", ("Bram", "Leo"), (), (), False),
            QuotedSceneResponse("b-4", "b-4", "Гость стучит по чайнику под взглядом мальчика.", "Хижина на скале", ("Bram", "Leo"), (), (), False),
        ),
        "sec-2": (
            QuotedSceneResponse("b-5", "b-5", "Мальчик просыпается утром в хижине.", "Хижина на скале", ("Leo", "Bram"), (), (), False),
        ),
    }

    def _save_narrative_scenes(sec_id: str, scenes: tuple[QuotedSceneResponse, ...]) -> None:
        with harness.uow.transaction() as tx:
            old_pass = tx.analyses.list_passes_for_book(harness.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="")
            target_pass = next(p for p in old_pass if p.section_id == sec_id)
            nar = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм повествования.",
                chapter_summary=f"In {sec_id} the characters face dramatic events inside the hut.",
                glossary_candidates=(),
                context_facts=(),
                scenes=scenes,
            )
            encoded = encode_pass(nar)
            encoded["input_suggestions"] = []
            encoded["input_context"] = thaw(target_pass.payload["input_context"])
            tx.analyses.save_pass(
                replace(target_pass, output_sha256=canonical_sha(encoded), payload=encoded)
            )

    for sid, scs in scene_plans.items():
        _save_narrative_scenes(sid, scs)

    # Re-plan generation against the updated manifest!
    with harness.uow.transaction() as tx:
        head = tx.illustrations.get_head(harness.book_id)
        assert head.settings_id is not None
        snap = harness.source.snapshot(tx, harness.book_id)
        assert snap.ready and snap.manifest is not None and snap.manifest_sha256 is not None
        tx.illustrations.revoke_generation(harness.book_id, harness.generation_id, reason_code="replan")
        gen1, _ = tx.illustrations.create_or_get_generation(
            harness.book_id,
            settings_id=head.settings_id,
            request_key="req-mri3-gen1",
            source_sha256=harness.source_sha,
            source_authority=snap.source_authority or {},
            requested_sections=harness.section_ids,
        )
        gen1 = tx.illustrations.seal_manifest(harness.book_id, gen1.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        copied_items = [replace(item, generation_id=gen1.id) for item in (leo_ent, leo_card, bram_ent, bram_card)]
        tx.illustrations.upsert_registry_items(gen1.id, copied_items)
        reg_sha = canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied_items])
        gen1 = tx.illustrations.seal_registry(harness.book_id, gen1.id, registry_sha256=reg_sha)
        harness.generation_id = gen1.id
        harness.chapter.plan_chapter_scopes(tx, gen1, snap)

    await _drain_chapter_tasks(harness)

    # 1. Verify prior_environment_context delivery & guards & new 4:3 directive in prompt_en!
    assert "prior_environment_context" not in prompt_wire_by_sec["sec-0"]
    sec1_prior_env = prompt_wire_by_sec["sec-1"].get("prior_environment_context", "")
    assert "шторм" in sec1_prior_env and "камине" in sec1_prior_env
    assert len(sec1_prior_env.encode("utf-8")) <= 450
    assert "prior_environment_context" not in prompt_wire_by_sec["sec-2"]
    assert MONOCHROME_INK_DIRECTIVE in _fact_test_moment(harness, "sec-1")["prompt_en"]

    # 2. PROMPT.input_sha256 invalidates when instructions OR prior_environment_context change.
    with harness.uow.read_transaction() as tx:
        rev = tx.illustrations.get_head(harness.book_id).settings_revision
        assert rev is not None
    dummy_card = SelectedMomentCard(
        "c-env", "sec-1", "sec-1:scene:3", "T", "E", "S", "R", "action",
        format_position_key(1, 3, 10), (), "b-4", ("Bram",), (), "b-4", "b-4",
    )
    app_bram = IllustrationAppearance("ent-bram", "Брэм", "Брэм", "Broad frame.", name_en="Bram")
    p_base = _build_prompt_scope_spec(
        section_id="sec-1", section_order=1, section_title="Chapter 2", scope_key="p:env",
        moment_card=dummy_card, characters=[app_bram], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        prior_environment_context="В полночь бушует шторм.", anchor_quotes=["Bram tapped the kettle"],
        revision=rev, route_id="route-1",
    )
    p_other_env = _build_prompt_scope_spec(
        section_id="sec-1", section_order=1, section_title="Chapter 2", scope_key="p:env",
        moment_card=dummy_card, characters=[app_bram], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        prior_environment_context="В камине горит яркий огонь.", anchor_quotes=["Bram tapped the kettle"],
        revision=rev, route_id="route-1",
    )
    assert p_base.summary["instructions_sha256"] == canonical_sha(_V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT])
    assert p_base.input_sha256 != p_other_env.input_sha256
    with patch.dict(
        _V2_STAGE_INSTRUCTIONS,
        {IllustrationScopeStage.PROMPT: _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT] + " "},
    ):
        p_mut_instr = _build_prompt_scope_spec(
            section_id="sec-1", section_order=1, section_title="Chapter 2", scope_key="p:env",
            moment_card=dummy_card, characters=[app_bram], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
            prior_environment_context="В полночь бушует шторм.", anchor_quotes=["Bram tapped the kettle"],
            revision=rev, route_id="route-1",
        )
    assert p_mut_instr.input_sha256 != p_base.input_sha256

    # 3. CHAPTER cache reuse + full invalidation on instructions, style directive, and prior chapter tail!
    def _plan_new_gen(req_key: str) -> dict[str, IllustrationScope]:
        with harness.uow.transaction() as tx:
            head = tx.illustrations.get_head(harness.book_id)
            assert head.settings_id is not None and head.active_generation_id is not None
            snap_cur = harness.source.snapshot(tx, harness.book_id)
            assert snap_cur.ready and snap_cur.manifest is not None and snap_cur.manifest_sha256 is not None
            prev_gen = tx.illustrations.get_generation(harness.book_id, head.active_generation_id)
            assert prev_gen is not None and prev_gen.registry_sha256 is not None
            tx.illustrations.revoke_generation(harness.book_id, prev_gen.id, reason_code="replan")
            gen_new, _ = tx.illustrations.create_or_get_generation(
                harness.book_id,
                settings_id=head.settings_id,
                request_key=req_key,
                source_sha256=harness.source_sha,
                source_authority=snap_cur.source_authority or {},
                requested_sections=harness.section_ids,
            )
            gen_new = tx.illustrations.seal_manifest(harness.book_id, gen_new.id, manifest=snap_cur.manifest, manifest_sha256=snap_cur.manifest_sha256)
            gen_new = tx.illustrations.seal_registry(harness.book_id, gen_new.id, registry_sha256=prev_gen.registry_sha256)
            harness.chapter.plan_chapter_scopes(tx, gen_new, snap_cur)
            return {
                s.section_id: s
                for s in tx.illustrations.list_scopes(gen_new.id, stage=IllustrationScopeStage.CHAPTER)
                if s.section_id is not None
            }

    # 3a. Warm identical replan -> all 3 CHAPTER scopes reused immediately.
    warm_ch = _plan_new_gen("req-mri3-warm")
    assert all(s.state is IllustrationScopeState.ACCEPTED and s.summary.get("reused") is True for s in warm_ch.values())

    # 3b. Mutating CANDIDATES instructions -> misses CHAPTER cache.
    with patch.dict(
        _V2_STAGE_INSTRUCTIONS,
        {IllustrationScopeStage.CANDIDATES: _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.CANDIDATES] + " "},
    ):
        cand_miss = _plan_new_gen("req-mri3-cand-mut")
    assert all(s.state is IllustrationScopeState.PENDING for s in cand_miss.values())

    # 3c. Mutating PROMPT instructions -> misses CHAPTER cache.
    with patch.dict(
        _V2_STAGE_INSTRUCTIONS,
        {IllustrationScopeStage.PROMPT: _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT] + " "},
    ):
        prompt_miss = _plan_new_gen("req-mri3-prompt-mut")
    assert all(s.state is IllustrationScopeState.PENDING for s in prompt_miss.values())

    # 3d. Mutating style directive -> misses CHAPTER cache.
    with patch.dict(
        _STYLE_DIRECTIVES,
        {ILLUSTRATION_STYLE_MONOCHROME_INK: MONOCHROME_INK_DIRECTIVE + ", extra"},
    ):
        dir_miss = _plan_new_gen("req-mri3-dir-mut")
    assert all(s.state is IllustrationScopeState.PENDING for s in dir_miss.values())

    # 3e. Mutating sec-0 last scene summary (leaving sec-1 & sec-2 unchanged!) invalidates sec-1 CHAPTER cache (prior_chapter_tail_sha256) while sec-2 STILL hits cache!
    _save_narrative_scenes(
        "sec-0",
        (
            QuotedSceneResponse("b-0", "b-0", "В полночь бушует ледяной шторм и сверкают молнии.", "Хижина на скале в море", ("Leo",), (), (), False),
        ),
    )
    tail_miss = _plan_new_gen("req-mri3-tail-mut")
    assert tail_miss["sec-0"].state is IllustrationScopeState.PENDING  # sec-0 itself changed
    assert tail_miss["sec-1"].state is IllustrationScopeState.PENDING  # sec-1 invalidated by sec-0 tail change!
    assert tail_miss["sec-2"].state is IllustrationScopeState.ACCEPTED and tail_miss["sec-2"].summary.get("reused") is True

    # 4. Wire budget: prior_environment_context degrades FIRST while keeping FULL local_context_blocks intact!
    tight_sections = [
        ("t-0", "Ch 1", 0, [("tb-0", "Leo listened to the storm.")]),
        ("t-1", "Ch 2", 1, [("tb-1", "The dark stone corridor echoed with distant thunder."), ("tb-2", "Leo held the lantern up beside the iron door.")]),
    ]
    tight_leo, tight_leo_card = _anchored_character_items(_entity_item("ent-tleo", "Leo"), tight_sections)
    tight_wires: list[dict[str, Any]] = []

    def _tight_env_handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][-1]
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(blk, event_id=f"ev-{blk['block_id']}", action="Leo held the lantern up" if "lantern" in blk["text"] else blk["text"], participants=("Leo",)),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(selected_candidate_ids=(cid,), selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключ"),))
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        tight_wires.append(data)
        return _chapter_prompt_v2(req, "Subject 1 lifts a lantern.")

    # Measure exact t-1 PROMPT size with full local_context_blocks WITHOUT vs WITH prior_environment_context.
    long_prior_summary = "В полночь бушует сильный морской шторм, грохочут волны и завывает ледяной ветер за стенами хижины на скале."
    probe_policy = IllustrationPolicy()
    base_payload = {
        "anchor_quotes": ["Leo held the lantern up"],
        "characters": [{"name_en": "Leo", "caption_name": "Leo", "description_en": "Broad silhouette."}],
        "style": "monochrome_ink",
        "event_ru": "Событие в сцене.",
        "scene_location_ru": "Зал",
        "scene_summary": "Сцена в Ch 2.",
        "local_context_blocks": [
            "The dark stone corridor echoed with distant thunder.",
            "Leo held the lantern up",
        ],
    }
    probe_sizer = harness.runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_CHAPTER)
    no_prior_bytes = probe_sizer.measure(
        IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_PROMPT, stage=IllustrationScopeStage.PROMPT,
            input_payload=base_payload, book_id="probe", conditions_id=None, policy=probe_policy,
        )
    ).size_bytes
    with_prior_bytes = probe_sizer.measure(
        IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_PROMPT, stage=IllustrationScopeStage.PROMPT,
            input_payload={**base_payload, "prior_environment_context": long_prior_summary},
            book_id="probe", conditions_id=None, policy=probe_policy,
        )
    ).size_bytes
    assert with_prior_bytes > no_prior_bytes + 120
    # Ceiling sits strictly between `no_prior_bytes` and `with_prior_bytes`: prior_environment_context MUST drop first, keeping BOTH local_context_blocks!
    between_target = no_prior_bytes + 20
    assert between_target < with_prior_bytes
    tight_env_policy = IllustrationPolicy(max_request_bytes=between_target + 1200)

    tight_harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=tight_sections,
        registry_items_spec=[tight_leo, tight_leo_card],
        handler=_tight_env_handler,
        policy=tight_env_policy,
        book_id="book-mri3-degrade-first",
    )
    # Give t-0 the long_prior_summary in same location "Зал" so t-1 resolves prior_environment_context.
    with tight_harness.uow.transaction() as tx:
        t0_pass = next(
            p for p in tx.analyses.list_passes_for_book(tight_harness.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="")
            if p.section_id == "t-0"
        )
        t0_nar = NarrativeAnalysisResponse(
            translation_instructions="Сохранять спокойный ритм повествования.",
            chapter_summary="In the first chapter a midnight storm batters the stone hut.",
            glossary_candidates=(),
            context_facts=(),
            scenes=(QuotedSceneResponse("tb-0", "tb-0", long_prior_summary, "Зал", ("Leo",), (), (), False),),
        )
        t0_enc = encode_pass(t0_nar)
        t0_enc["input_suggestions"] = []
        t0_enc["input_context"] = thaw(t0_pass.payload["input_context"])
        tx.analyses.save_pass(replace(t0_pass, output_sha256=canonical_sha(t0_enc), payload=t0_enc))
        snap_t = tight_harness.source.snapshot(tx, tight_harness.book_id)
        head_t = tx.illustrations.get_head(tight_harness.book_id)
        assert snap_t.ready and snap_t.manifest is not None and snap_t.manifest_sha256 is not None and head_t.settings_id is not None
        tx.illustrations.revoke_generation(tight_harness.book_id, tight_harness.generation_id, reason_code="replan")
        gen_t, _ = tx.illustrations.create_or_get_generation(
            tight_harness.book_id, settings_id=head_t.settings_id, request_key="req-tight-env",
            source_sha256=tight_harness.source_sha, source_authority=snap_t.source_authority or {},
            requested_sections=("t-1",),
        )
        gen_t = tx.illustrations.seal_manifest(tight_harness.book_id, gen_t.id, manifest=snap_t.manifest, manifest_sha256=snap_t.manifest_sha256)
        copied_t = [replace(item, generation_id=gen_t.id) for item in (tight_leo, tight_leo_card)]
        tx.illustrations.upsert_registry_items(gen_t.id, copied_t)
        gen_t = tx.illustrations.seal_registry(
            tight_harness.book_id, gen_t.id,
            registry_sha256=canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied_t]),
        )
        tight_harness.generation_id = gen_t.id
        tight_harness.chapter.plan_chapter_scopes(tx, gen_t, snap_t)

    await _drain_chapter_tasks(tight_harness)
    assert len(tight_wires) == 1
    assert "prior_environment_context" not in tight_wires[0]
    assert tight_wires[0]["local_context_blocks"] == [
        "The dark stone corridor echoed with distant thunder.",
        "Leo held the lantern up",
    ]


async def test_mri1_underfootwear_read_time_guard_and_extract_prompt_budget(
    tmp_path: Path,
) -> None:
    """MR I1 (audit): legacy cached state_change socks in footwear stay in the same scene and drop in the next scene,
    permanent barefoot and outer footwear state_change cross scene boundaries, and EXTRACT prompt stays <= 1850 UTF-8 bytes."""
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS

    extract_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "ночная одежда/пижама/носки/босиком" in extract_instr
    assert len(extract_instr.encode("utf-8")) <= 1850
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Hagrid", "Гарри", "Хагрид", "Хогвартс", "Дурсль"):
        assert forbidden not in extract_instr

    sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Leo, Maya, and Sam stood beside the wardrobe.")]),
        ("sec-1", "Chapter 2", 1, [("b-1", "Leo, Maya, and Sam walked across the sunny stone courtyard.")]),
    ]
    leo_ent, leo_card = _anchored_character_items(
        _entity_item("ent-leo", "Leo"), sections, appearance_en="Slender boy silhouette"
    )
    maya_ent, maya_card = _anchored_character_items(
        _entity_item("ent-maya", "Maya"), sections, appearance_en="Tall girl silhouette"
    )
    sam_ent, sam_card = _anchored_character_items(
        _entity_item("ent-sam", "Sam"), sections, appearance_en="Sturdy boy silhouette"
    )

    def _v2_fact(
        fid: str, eid: str, sec: int, char: int, scope: str, slots: list[str], desc_en: str,
        *, extract_rules_version: int = 4,
    ) -> RegistryItem:
        base = _fact_item(fid, eid, section_order=sec, char_start=char, temporal_scope=scope, desc_ru="Деталь", desc_en=desc_en)
        pay = {
            **base.raw_payload(), "schema_version": 2, "slots": slots, "operation": "set",
            "known_at_position_key": base.position_key, "form_key": "human",
            "extract_rules_version": extract_rules_version,
        }
        return replace(base, payload=pay, payload_sha256=canonical_sha(pay))

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(blk, action=blk["text"], participants=("Leo", "Maya", "Sam")),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        return _chapter_prompt_v2(
            req,
            "Subject 1, Subject 2, and Subject 3 stand together",
            caption_en="Three children walk across the yard",
        )

    harness = _seed_book_with_registry(
        tmp_path,
        sections_spec=sections,
        registry_items_spec=[
            leo_ent, leo_card, maya_ent, maya_card, sam_ent, sam_card,
            # Legacy cached v4 state_change socks for Leo: visible in sec-0, dropped in sec-1!
            _v2_fact("f-leo-socks", "ent-leo", 0, 1, "state_change", ["footwear"], "Puts on a pair of socks.", extract_rules_version=4),
            # Permanent barefoot for Maya: survives into sec-1!
            _v2_fact("f-maya-bare", "ent-maya", 0, 1, "permanent", ["footwear"], "Barefoot", extract_rules_version=4),
            # Outer footwear + socks state_change for Sam: survives into sec-1!
            _v2_fact("f-sam-shoes", "ent-sam", 0, 1, "state_change", ["footwear"], "White socks and leather shoes", extract_rules_version=4),
        ],
        handler=_handler,
        book_id="book-mri1-underfootwear-guard",
    )
    await _drain_chapter_tasks(harness)

    m0 = _fact_test_moment(harness, "sec-0")
    m0_by_id = {c["entity_id"]: c["description_en"] for c in m0["character_descriptions"]}
    assert "Puts on a pair of socks." in m0_by_id["ent-leo"]
    assert "Barefoot" in m0_by_id["ent-maya"]
    assert "White socks and leather shoes" in m0_by_id["ent-sam"]

    m1 = _fact_test_moment(harness, "sec-1")
    m1_by_id = {c["entity_id"]: c["description_en"] for c in m1["character_descriptions"]}
    assert "socks" not in m1_by_id["ent-leo"].lower()
    assert "Barefoot" in m1_by_id["ent-maya"]
    assert "White socks and leather shoes" in m1_by_id["ent-sam"]


def test_mri2_night_scene_detection_daylight_guard_reuse_and_prompt_rules() -> None:
    """MR I2: night detector (with lookbehinds + pre-redaction summary/prior_env), daylight contradiction validator,
    cache reuse guard on scene_composition_en, and book-neutral PROMPT refinements."""
    from linguary.application.illustration_chapter import (
        _build_prompt_scope_spec,
        _can_reuse_render_scope_payload,
        _is_confirmed_night_scene,
        _summary_is_confirmed_night,
    )
    from linguary.application.illustration_validation import (
        find_daylight_contradiction_in_night_scene,
    )
    from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
    from linguary.domain.illustrations import (
        ILLUSTRATION_STYLE_INK_WATERCOLOR,
        IllustrationScope,
        IllustrationSettingsRevision,
    )

    # 1. find_daylight_contradiction_in_night_scene rejects daylight / overcast-daylight without a rigid night whitelist.
    for bad_text in (
        "Cold, overcast slate-blue light across the doorway",
        "Dark sea and low overcast clouds outside the hut",
        "Gray overcast sky above the cliff",
        "Overcast, pale gray lighting",
        "Daylight pouring through the cracks",
        "Warm sunlight across the stone floor",
        "Sunlit doorway and wooden bench",
        "Sunny courtyard beyond the gate",
        "Bright morning over the sea",
        "Cool morning light through the shutter",
        "Golden afternoon sun on the walls",
        "Clear blue sky over the roof",
        "Harsh midday light and noon sun",
    ):
        assert find_daylight_contradiction_in_night_scene(bad_text) is not None, bad_text

    for ok_text in (
        "",
        "   ",
        "Crisp lantern light casting clean ink shadows",
        "Soft shadows",
        "Warm hearth glow and flickering firelight",
        "Dim stormlight through the open doorway",
        "Pitch-black night sky lit by a flash of lightning",
        "Overcast night sky above dark waves",
        "Overcast mist, dim lantern light on wet stone",
        "Deep midnight-blue sky over the cottage",
        "A sunny smile lit by candle glow",
    ):
        assert find_daylight_contradiction_in_night_scene(ok_text) is None, ok_text

    # 2. _is_confirmed_night_scene respects lookbehinds ("tomorrow morning" / "завтра утром") and rejects daytime markers.
    assert _is_confirmed_night_scene(scene_summary="В полночь на скале бушует шторм.")
    assert _is_confirmed_night_scene(scene_summary="At midnight a stranger knocks on the door.")
    assert _is_confirmed_night_scene(
        prior_environment_context="В полночь бушует морской шторм.",
        scene_summary="Гость говорит, что завтра утром они уедут в город.",
    )
    assert _is_confirmed_night_scene(
        prior_environment_context="Midnight storm batters the hut.",
        scene_summary="The visitor promises to leave tomorrow morning.",
    )
    assert _is_confirmed_night_scene(scene_summary="Ночью мальчик читает старый дневник при свече.")
    assert _is_confirmed_night_scene(scene_summary="Ночью они ждут до утра в тихой комнате.")

    for non_night_kwargs in (
        {"scene_summary": "Герои идут по улице."},
        {"scene_summary": "В тёмной пещере мерцает факел."},
        {"scene_summary": "Человек в ночной рубашке спорит у стола."},
        {"scene_summary": "Герой вспоминает прошлой ночью услышанный шум."},
        {"scene_summary": "They talked about last night while walking."},
        {"prior_environment_context": "В полночь бушует шторм.", "scene_summary": "Утром мальчик просыпается."},
        {"prior_environment_context": "В полночь бушует шторм.", "scene_summary": "Днём на улице светло."},
        {"prior_environment_context": "В полночь бушует шторм.", "scene_summary": "В полдень гости собираются во дворе."},
        {"prior_environment_context": "В полночь бушует шторм.", "scene_summary": "Солнечный день в саду."},
        {"prior_environment_context": "At midnight the storm raged.", "scene_summary": "In the afternoon they walk outside."},
        {"prior_environment_context": "At midnight the storm raged.", "scene_summary": "At noon the hall is crowded."},
        {"prior_environment_context": "At midnight the storm raged.", "scene_summary": "Midday light fills the corridor."},
        {"prior_environment_context": "В полночь бушует шторм.", "scene_summary": "На следующий день буря стихла."},
    ):
        assert not _is_confirmed_night_scene(**non_night_kwargs), non_night_kwargs

    # 3. _build_prompt_scope_spec computes is_confirmed_night from pre-redaction context without leaking forbidden names.
    now = datetime(2026, 12, 30, tzinfo=UTC)
    policy = IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY)
    rev_wc = IllustrationSettingsRevision(
        id="rev-mri2",
        book_id="book-mri2",
        revision=1,
        settings_sha256="a" * 64,
        settings=IllustrationSettings(
            enabled=True,
            style=ILLUSTRATION_STYLE_INK_WATERCOLOR,
            model_reference="m",
            model_prompts="m",
            policy=policy,
        ),
        created_at=now,
    )
    card = SelectedMomentCard(
        "cand-door", "sec-1", "sec-1:scene:0", "T", "Великан выбивает дверь.", "S", "R", "action",
        format_position_key(1, 0, 20), (), "b-0", ("giant of a man",), (), "b-0", "b-0",
    )
    char = IllustrationAppearance("ent-bram", "великан", "великан", "Huge tall frame.", name_en="giant of a man")
    spec_night_forb = _build_prompt_scope_spec(
        section_id="sec-1", section_order=1, section_title="Ch 2", scope_key="prompt:sec-1:cand-door",
        moment_card=card, characters=[char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        scene_location_ru="Хижина на скале",
        scene_summary="Брэм выбивает дверь и говорит про завтра утром.",
        prior_environment_context="В полночь бушует шторм, а Брэм подходит к хижине.",
        anchor_quotes=["A giant of a man knocked down the door"],
        local_context_blocks=["A giant of a man knocked down the door"],
        caption_names={"ent-bram": "giant of a man"},
        forbidden_caption_names=("Bram",),
        revision=rev_wc, route_id="r1",
    )
    assert spec_night_forb.summary["is_confirmed_night"] is True
    assert _summary_is_confirmed_night(spec_night_forb.summary) is True
    assert "scene_summary" not in spec_night_forb.summary["request_input"]
    assert "prior_environment_context" not in spec_night_forb.summary["request_input"]

    # 4. _validate_render_response rejects daylight/overcast in lighting_en and setting_en on confirmed night,
    #    allows valid night lighting ("Crisp lantern light", "Soft shadows", "hearth glow"), and allows daylight in day scenes.
    chapter = IllustrationChapter(
        unit_of_work=None,  # type: ignore[arg-type]
        source=None,  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )
    night_scope = IllustrationScope(
        id="sc-night", generation_id="g1", parent_scope_id=None,
        stage=IllustrationScopeStage.PROMPT, scope_key=spec_night_forb.scope_key,
        section_id="sec-1", section_order=1, section_title="Ch 2",
        input_sha256="b" * 64, state=IllustrationScopeState.PENDING,
        task_id=None, reason_code=None, attempt_id=None, output_sha256=None,
        payload=None, summary=spec_night_forb.summary, created_at=now, updated_at=now,
    )
    day_scope = replace(night_scope, id="sc-day", summary={**spec_night_forb.summary, "is_confirmed_night": False})

    def _make_v2(**overrides: str) -> IllustrationPromptV2Response:
        base = {
            "action_en": "Subject 1 steps across the broken doorway",
            "staging_en": "Subject 1 fills the doorway in the midground",
            "setting_en": "Splintered wooden hut doorway facing dark stormy waves",
            "camera_en": "Horizontal 4:3 medium shot",
            "lighting_en": "Crisp lantern light and warm hearth glow",
            "caption_en": "A giant of a man enters the hut",
        }
        base.update(overrides)
        return IllustrationPromptV2Response(**base)

    for ok_light in ("Crisp lantern light", "Soft shadows", "Warm hearth glow"):
        assert chapter._validate_render_response(night_scope, _make_v2(lighting_en=ok_light), rev_wc).ok

    r_light = chapter._validate_render_response(
        night_scope, _make_v2(lighting_en="Cold, overcast slate-blue light"), rev_wc
    )
    assert not r_light.ok and "lighting_en" in r_light.repair_reason and "overcast slate-blue light" in r_light.repair_reason
    r_set = chapter._validate_render_response(
        night_scope, _make_v2(setting_en="Hut doorway with low overcast clouds outside"), rev_wc
    )
    assert not r_set.ok and "setting_en" in r_set.repair_reason and "overcast clouds" in r_set.repair_reason

    # Daytime scene allows overcast/daylight freely.
    assert chapter._validate_render_response(
        day_scope,
        _make_v2(
            setting_en="Hut doorway with low overcast clouds outside",
            lighting_en="Cold, overcast slate-blue light",
        ),
        rev_wc,
    ).ok

    # 5. _can_reuse_render_scope_payload rejects poisoned cached scene_composition_en via target_summary or reusable.summary.
    poisoned_scope = replace(
        night_scope,
        state=IllustrationScopeState.ACCEPTED,
        output_sha256="c" * 64,
        summary={},  # compacted DB summary
        payload={
            "schema_version": 2,
            "scene_composition_en": (
                "Subject 1 steps into the doorway. Low overcast clouds hang over the sea. "
                "Cold, overcast slate-blue light fills the hut."
            ),
            "caption_en": "A giant of a man enters the hut",
        },
    )
    assert not _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT, policy, poisoned_scope, target_summary=spec_night_forb.summary
    )
    assert not _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT,
        policy,
        replace(poisoned_scope, summary={"request_input": {"scene_summary": "В полночь бушует шторм."}}),
    )
    assert _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT, policy, poisoned_scope, target_summary=day_scope.summary
    )
    clean_night_scope = replace(
        poisoned_scope,
        payload={
            "schema_version": 2,
            "scene_composition_en": (
                "Subject 1 steps into the doorway. Dark stormy sea outside. Soft shadows and hearth glow."
            ),
            "caption_en": "A giant of a man enters the hut",
        },
    )
    assert _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT, policy, clean_night_scope, target_summary=spec_night_forb.summary
    )

    # 6. _V2_STAGE_INSTRUCTIONS[PROMPT] carries targeted night/crowd/chair refinements and stays book-neutral; EXTRACT <= 1850 B.
    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "overcast sky/clouds" in prompt_instr and "daylight" in prompt_instr
    assert "людной сцене" in prompt_instr and "пустым" in prompt_instr
    assert "стуле или табурете" in prompt_instr and "сиденье" in prompt_instr
    assert len(_V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT].encode("utf-8")) <= 1850
    for forbidden in ("Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall", "Dumbledore", "Hagrid", "Hogwarts", "Гарри", "Хагрид", "Хогвартс", "Дурсль"):
        assert forbidden not in prompt_instr


def test_mri2_local_context_blocks_three_prev_window_and_monotone_tiers() -> None:
    """MR I2: _extract_local_context_blocks includes up to 3 preceding blocks in [scene_start_idx, action_idx)
    and _PROMPT_CONTEXT_TIERS degrades strictly monotonically."""
    from linguary.application.illustration_chapter import (
        _PROMPT_CONTEXT_TIERS,
        _extract_local_context_blocks,
    )

    assert _PROMPT_CONTEXT_TIERS == (
        (700, 3),
        (700, 2),
        (700, 1),
        (350, 1),
        (350, 0),
        (180, 0),
    )

    raw_blocks = [
        ("b0", "Earlier scene outside the gate with a parked carriage."),
        ("b1", "Leo pushed a heavy trolley piled with a brass trunk and an owl cage. " + ("crowd noise " * 45)),
        ("b2", "Crowds of travellers hurried past the steam locomotive along the busy platform. " + ("luggage carts " * 40)),
        ("b3", "A red-haired family stopped beside the brick pillar between platforms nine and ten. " + ("whistles blew " * 40)),
        ("b4", "Leo took a deep breath and ran straight at the barrier. Afterward he stepped onto the hidden platform."),
    ]
    blocks = [
        DocumentBlock(bid, "sec-0", BlockType.PARAGRAPH, idx, text, SourceReference("c.xhtml", f"p{idx}"), SupportStatus.SUPPORTED)
        for idx, (bid, text) in enumerate(raw_blocks)
    ]
    order_by_id = {b.id: idx for idx, b in enumerate(blocks)}
    action_text = "Leo took a deep breath and ran straight at the barrier."
    anchor = SourceAnchor("b4", 0, len(action_text), action_text)

    # Scene starts at b1 -> default extracts [b1, b2, b3, b4_prefix], NEVER b0 and NEVER post-action text!
    card_from_b1 = SelectedMomentCard(
        "c1", "sec-0", "sec-0:scene:1", "T", "E", "S", "R", "action",
        format_position_key(0, 4, len(action_text)), (anchor,), "b4", ("Leo",), (), "b1", "b4",
    )
    ctx_full = _extract_local_context_blocks(blocks, order_by_id, card_from_b1)
    assert len(ctx_full) == 4
    assert all("carriage" not in item for item in ctx_full)
    assert "owl cage" in ctx_full[0] or "crowd noise" in ctx_full[0]
    assert "luggage carts" in ctx_full[1]
    assert "whistles blew" in ctx_full[2]
    assert ctx_full[3] == action_text
    assert "hidden platform" not in ctx_full[3]

    # Scene starts at b2 -> strictly bounded to [b2, b3, b4_prefix] (does not cross scene_start_idx into b1!).
    card_from_b2 = replace(card_from_b1, scene_start_block_id="b2")
    ctx_bounded = _extract_local_context_blocks(blocks, order_by_id, card_from_b2)
    assert len(ctx_bounded) == 3
    assert all("owl cage" not in item and "crowd noise" not in item for item in ctx_bounded)

    # Strict monotonicity across all 6 tiers!
    tier_sizes: list[int] = []
    for max_chars, max_prev in _PROMPT_CONTEXT_TIERS:
        tier_ctx = _extract_local_context_blocks(
            blocks, order_by_id, card_from_b1, max_chars_per_block=max_chars, max_previous_blocks=max_prev
        )
        assert len(tier_ctx) == max_prev + 1
        assert all(len(piece) <= max_chars for piece in tier_ctx)
        tier_sizes.append(sum(len(piece) for piece in tier_ctx))
    assert tier_sizes == sorted(tier_sizes, reverse=True)
    assert tier_sizes[0] > tier_sizes[-1]


async def test_mri2_e2e_night_guard_under_forbidden_captions_and_three_block_budget_priority(
    tmp_path: Path,
) -> None:
    """MR I2 e2e: (A) pre-redaction night guard rejects daylight lighting/setting and poisoned cache even when
    forbidden_caption_names strips scene_summary/prior_environment_context; (B) 3-block local_context_blocks
    window compresses 3->2->1 before dropping prior_environment_context under tight wire budget."""
    from sqlalchemy import update

    from linguary.adapters.db.illustration_models import IllustrationScopeRow
    from linguary.application.illustration_context import IllustrationContext
    from linguary.domain.book_conditions import thaw

    # --- Part A: Night guard with forbidden_caption_names + "завтра утром" + poisoned PROMPT cache ---
    night_sections = [
        ("sec-0", "Chapter 1", 0, [("b-0", "Leo listened to the midnight storm outside.")]),
        ("sec-1", "Chapter 2", 1, [("b-1", "A giant of a man knocked down the wooden door while Leo watched.")]),
    ]
    leo_ent, leo_card = _anchored_character_items(_entity_item("ent-leo", "Leo"), night_sections)
    bram_base = _entity_item("ent-bram", "Bram")
    bram_ent_raw = {
        **bram_base.raw_payload(),
        "canonical_name": "Bram",
        "aliases": ["giant of a man"],
        "alias_first_positions": {
            "giant of a man": format_position_key(1, 0, 14),
            "Bram": format_position_key(2, 0, 4),
        },
    }
    bram_ent = replace(bram_base, payload=bram_ent_raw, payload_sha256=canonical_sha(bram_ent_raw))
    bram_ent, bram_card = _anchored_character_items(
        bram_ent, night_sections, evidence_names=("giant of a man",)
    )

    night_wires: list[dict[str, Any]] = []
    prompt_attempt_idx = 0

    def _night_handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_attempt_idx
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            parts = ("Leo", "giant of a man") if blk["block_id"] == "b-1" else ("Leo",)
            return _chapter_candidates_v2(
                req,
                _chapter_event_v2(blk, event_id=f"ev-{blk['block_id']}", action=blk["text"], participants=parts),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой момент"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        night_wires.append(data)
        prompt_attempt_idx += 1
        if prompt_attempt_idx == 1:
            return IllustrationPromptV2Response(
                action_en="Subject 2 steps through the broken doorway while Subject 1 steps back",
                staging_en="Subject 1 in foreground, Subject 2 looming in the doorway",
                setting_en="Wooden hut doorway with low overcast clouds over the sea",
                camera_en="Horizontal 4:3 medium shot",
                lighting_en="Cold, overcast slate-blue light",
                caption_en="A giant of a man enters the hut",
            )
        return IllustrationPromptV2Response(
            action_en="Subject 2 steps through the broken doorway while Subject 1 steps back",
            staging_en="Subject 1 in foreground, Subject 2 looming in the doorway",
            setting_en="Splintered wooden hut doorway opening into dark stormy night",
            camera_en="Horizontal 4:3 medium shot",
            lighting_en="Crisp lantern light and dark night shadows",
            caption_en="A giant of a man enters the hut",
        )

    night_policy = IllustrationPolicy(max_repair_turns=2, max_calls_per_scope_activation=4)
    harness_night = _seed_book_with_registry(
        tmp_path,
        sections_spec=night_sections,
        registry_items_spec=[leo_ent, leo_card, bram_ent, bram_card],
        handler=_night_handler,
        policy=night_policy,
        book_id="book-mri2-night-forb",
    )
    with harness_night.uow.transaction() as tx:
        for sec_id, sc_summary in (
            ("sec-0", "В полночь бушует шторм; Брэм подходит к хижине."),
            ("sec-1", "Брэм выбивает дверь и говорит, что завтра утром они уедут."),
        ):
            p_old = next(
                p for p in tx.analyses.list_passes_for_book(harness_night.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="")
                if p.section_id == sec_id
            )
            b_id = "b-0" if sec_id == "sec-0" else "b-1"
            nar = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм повествования.",
                chapter_summary=f"In {sec_id} the storm rages around the stone hut at midnight.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(QuotedSceneResponse(b_id, b_id, sc_summary, "Хижина на скале", ("Leo",), (), (), False),),
            )
            enc = encode_pass(nar)
            enc["input_suggestions"] = []
            enc["input_context"] = thaw(p_old.payload["input_context"])
            tx.analyses.save_pass(replace(p_old, output_sha256=canonical_sha(enc), payload=enc))
        snap_n = harness_night.source.snapshot(tx, harness_night.book_id)
        head_n = tx.illustrations.get_head(harness_night.book_id)
        assert snap_n.ready and snap_n.manifest is not None and snap_n.manifest_sha256 is not None and head_n.settings_id is not None
        tx.illustrations.revoke_generation(harness_night.book_id, harness_night.generation_id, reason_code="replan")
        gen_n, _ = tx.illustrations.create_or_get_generation(
            harness_night.book_id, settings_id=head_n.settings_id, request_key="req-mri2-night-1",
            source_sha256=harness_night.source_sha, source_authority=snap_n.source_authority or {},
            requested_sections=("sec-1",),
        )
        gen_n = tx.illustrations.seal_manifest(harness_night.book_id, gen_n.id, manifest=snap_n.manifest, manifest_sha256=snap_n.manifest_sha256)
        copied_n = [replace(i, generation_id=gen_n.id) for i in (leo_ent, leo_card, bram_ent, bram_card)]
        tx.illustrations.upsert_registry_items(gen_n.id, copied_n)
        gen_n = tx.illustrations.seal_registry(
            harness_night.book_id, gen_n.id,
            registry_sha256=canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied_n]),
        )
        harness_night.generation_id = gen_n.id
        harness_night.chapter.plan_chapter_scopes(tx, gen_n, snap_n)

    await _drain_chapter_tasks(harness_night)

    # Attempt 1 rejected on night daylight contradiction, attempt 2 accepted; wire never leaked Bram/summaries!
    assert len(night_wires) == 2
    assert "Bram" in night_wires[0]["forbidden_caption_names"]
    assert "scene_summary" not in night_wires[0]
    assert "prior_environment_context" not in night_wires[0]
    with harness_night.uow.read_transaction() as tx:
        p_done = tx.illustrations.list_scopes(harness_night.generation_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
        ch_old = tx.illustrations.list_scopes(harness_night.generation_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        assert p_done.state is IllustrationScopeState.ACCEPTED and p_done.payload is not None
        assert p_done.summary["is_confirmed_night"] is True
        p_done_id = p_done.id
        ch_old_id = ch_old.id
        p_done_payload = thaw(p_done.payload)

    # Poison cached PROMPT with overcast daylight + compacted summary_json={}, and miss CHAPTER cache:
    # replan MUST reject reusing the poisoned PROMPT scope and regenerate cleanly!
    with harness_night.uow._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == p_done_id)
            .values(
                payload_json={
                    **p_done_payload,
                    "scene_composition_en": (
                        "Subject 2 enters. Low overcast clouds fill the sky. Cold, overcast slate-blue light."
                    ),
                },
                summary_json={},
            )
        )
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == ch_old_id)
            .values(input_sha256="stale-ch-cache")
        )
        session.commit()
    with harness_night.uow.transaction() as tx:
        head_n2 = tx.illustrations.get_head(harness_night.book_id)
        snap_n2 = harness_night.source.snapshot(tx, harness_night.book_id)
        assert head_n2.settings_id is not None and snap_n2.manifest is not None and snap_n2.manifest_sha256 is not None
        prev_gen = tx.illustrations.get_generation(harness_night.book_id, harness_night.generation_id)
        assert prev_gen is not None and prev_gen.registry_sha256 is not None
        tx.illustrations.revoke_generation(harness_night.book_id, prev_gen.id, reason_code="replan2")
        gen_n2, _ = tx.illustrations.create_or_get_generation(
            harness_night.book_id, settings_id=head_n2.settings_id, request_key="req-mri2-night-2",
            source_sha256=harness_night.source_sha, source_authority=snap_n2.source_authority or {},
            requested_sections=("sec-1",),
        )
        gen_n2 = tx.illustrations.seal_manifest(harness_night.book_id, gen_n2.id, manifest=snap_n2.manifest, manifest_sha256=snap_n2.manifest_sha256)
        copied_n2 = [replace(i, generation_id=gen_n2.id) for i in (leo_ent, leo_card, bram_ent, bram_card)]
        tx.illustrations.upsert_registry_items(gen_n2.id, copied_n2)
        gen_n2 = tx.illustrations.seal_registry(harness_night.book_id, gen_n2.id, registry_sha256=prev_gen.registry_sha256)
        harness_night.generation_id = gen_n2.id
        harness_night.chapter.plan_chapter_scopes(tx, gen_n2, snap_n2)

    await _drain_chapter_tasks(harness_night)
    assert len(night_wires) == 3  # poisoned daylight PROMPT cache was NOT reused!
    with harness_night.uow.read_transaction() as tx:
        p_new = tx.illustrations.list_scopes(harness_night.generation_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
        assert p_new.summary.get("reused_from_scope_id") is None

    # --- Part B: 3-preceding-block window compresses 3->2->1 BEFORE dropping prior_environment_context ---
    b1_text = "Leo wheeled a heavy trolley carrying a wooden trunk and a brass cage across the stone platform."
    b2_text = "Lanterns swung overhead as midnight mist curled around the dark arches and iron pillars."
    b3_text = "A family of travellers stood near the tall brick column whispering nervously beside their trunks."
    b4_text = "Leo gripped the trolley handle and ran toward the brick wall."
    prop_sections = [
        ("p-0", "Ch 1", 0, [("pb-0", "Leo waited at the station at midnight.")]),
        ("p-1", "Ch 2", 1, [("pb-1", b1_text), ("pb-2", b2_text), ("pb-3", b3_text), ("pb-4", b4_text)]),
    ]
    p_leo, p_leo_card = _anchored_character_items(_entity_item("ent-pleo", "Leo"), prop_sections)
    prior_midnight = "В полночь над платформой сгущается туман и завывает ледяной ветер."

    def _run_prop_budget(book_suffix: str, policy: IllustrationPolicy) -> dict[str, Any]:
        wires: list[dict[str, Any]] = []

        def _h(req: LLMRequest[Any], _n: int) -> Any:
            data = json.loads(req.input_text)
            if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
                blk = data["blocks"][-1]
                return _chapter_candidates_v2(
                    req, _chapter_event_v2(blk, event_id=f"ev-{blk['block_id']}", action=b4_text if blk["block_id"] == "pb-4" else blk["text"], participants=("Leo",)),
                )
            if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
                cid = data["candidates"][0]["candidate_id"]
                return IllustrationSelectionResponse(selected_candidate_ids=(cid,), selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключ"),))
            assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
            wires.append(data)
            return _chapter_prompt_v2(req, "Subject 1 pushes a trolley toward the brick pillar.")

        h = _seed_book_with_registry(
            tmp_path,
            sections_spec=prop_sections,
            registry_items_spec=[p_leo, p_leo_card],
            handler=_h,
            policy=policy,
            book_id=f"book-mri2-prop-{book_suffix}",
        )
        with h.uow.transaction() as tx:
            p0_pass = next(
                p for p in tx.analyses.list_passes_for_book(h.book_id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="")
                if p.section_id == "p-0"
            )
            p0_nar = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм повествования.",
                chapter_summary="At midnight mist covers the stone station platform.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(QuotedSceneResponse("pb-0", "pb-0", prior_midnight, "Зал", ("Leo",), (), (), False),),
            )
            p0_enc = encode_pass(p0_nar)
            p0_enc["input_suggestions"] = []
            p0_enc["input_context"] = thaw(p0_pass.payload["input_context"])
            tx.analyses.save_pass(replace(p0_pass, output_sha256=canonical_sha(p0_enc), payload=p0_enc))
            snap_p = h.source.snapshot(tx, h.book_id)
            head_p = tx.illustrations.get_head(h.book_id)
            assert snap_p.ready and snap_p.manifest is not None and snap_p.manifest_sha256 is not None and head_p.settings_id is not None
            tx.illustrations.revoke_generation(h.book_id, h.generation_id, reason_code="replan")
            gen_p, _ = tx.illustrations.create_or_get_generation(
                h.book_id, settings_id=head_p.settings_id, request_key=f"req-prop-{book_suffix}",
                source_sha256=h.source_sha, source_authority=snap_p.source_authority or {},
                requested_sections=("p-1",),
            )
            gen_p = tx.illustrations.seal_manifest(h.book_id, gen_p.id, manifest=snap_p.manifest, manifest_sha256=snap_p.manifest_sha256)
            copied_p = [replace(i, generation_id=gen_p.id) for i in (p_leo, p_leo_card)]
            tx.illustrations.upsert_registry_items(gen_p.id, copied_p)
            gen_p = tx.illustrations.seal_registry(
                h.book_id, gen_p.id,
                registry_sha256=canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied_p]),
            )
            h.generation_id = gen_p.id
            h.chapter.plan_chapter_scopes(tx, gen_p, snap_p)
        return {"harness": h, "wires": wires}

    # 1. Generous budget -> all 3 preceding blocks + action block AND prior_environment_context delivered!
    open_run = _run_prop_budget("open", IllustrationPolicy())
    await _drain_chapter_tasks(open_run["harness"])
    assert len(open_run["wires"]) == 1
    assert open_run["wires"][0]["local_context_blocks"] == [b1_text, b2_text, b3_text, b4_text]
    assert open_run["wires"][0]["prior_environment_context"] == prior_midnight

    # 2. Tight budget between (700, 1)+prior and (700, 2)+prior -> compresses local_context_blocks to 1 prev block
    #    while PRESERVING prior_environment_context!
    with open_run["harness"].uow.read_transaction() as tx:
        rev_p = tx.illustrations.get_head(open_run["harness"].book_id).settings_revision
        assert rev_p is not None
    sizer_p = open_run["harness"].runtime.sizer_for(rev_p, LLMCallStage.ILLUSTRATION_CHAPTER)

    def _measure_prop(ctx: list[str], prior: str | None) -> int:
        payload: dict[str, Any] = {
            "anchor_quotes": [b4_text],
            "characters": [{"name_en": "Leo", "caption_name": "Leo", "description_en": "Broad silhouette."}],
            "style": "monochrome_ink",
            "event_ru": "Событие в сцене.",
            "scene_location_ru": "Зал",
            "scene_summary": "Сцена в Ch 2.",
            "local_context_blocks": ctx,
        }
        if prior is not None:
            payload["prior_environment_context"] = prior
        return sizer_p.measure(
            IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_PROMPT, stage=IllustrationScopeStage.PROMPT,
                input_payload=payload, book_id="probe", conditions_id=None, policy=IllustrationPolicy(),
            )
        ).size_bytes

    size_1_prior = _measure_prop([b3_text, b4_text], prior_midnight)
    size_2_prior = _measure_prop([b2_text, b3_text, b4_text], prior_midnight)
    assert size_2_prior > size_1_prior + 40
    tight_prop_target = size_1_prior + 15
    assert tight_prop_target < size_2_prior

    tight_run = _run_prop_budget("tight", IllustrationPolicy(max_request_bytes=tight_prop_target + 1200))
    await _drain_chapter_tasks(tight_run["harness"])
    assert len(tight_run["wires"]) == 1
    assert tight_run["wires"][0]["prior_environment_context"] == prior_midnight
    assert tight_run["wires"][0]["local_context_blocks"] == [b3_text, b4_text]

    # 3. Budget strictly below (700, 1)+prior drops prior_environment_context BEFORE compressing below (700, 1),
    #    while preserving is_confirmed_night=True on the PROMPT scope summary!
    size_1_no_prior = _measure_prop([b3_text, b4_text], None)
    assert size_1_prior > size_1_no_prior + 40
    drop_prior_target = size_1_no_prior + 15
    assert drop_prior_target < size_1_prior

    drop_prior_run = _run_prop_budget(
        "drop-prior", IllustrationPolicy(max_request_bytes=drop_prior_target + 1200)
    )
    await _drain_chapter_tasks(drop_prior_run["harness"])
    assert len(drop_prior_run["wires"]) == 1
    assert "prior_environment_context" not in drop_prior_run["wires"][0]
    assert b3_text in drop_prior_run["wires"][0]["local_context_blocks"]
    assert drop_prior_run["wires"][0]["local_context_blocks"][-1] == b4_text
    with drop_prior_run["harness"].uow.read_transaction() as tx:
        p_drop = tx.illustrations.list_scopes(
            drop_prior_run["harness"].generation_id, stage=IllustrationScopeStage.PROMPT, section_id="p-1"
        )[0]
        assert p_drop.summary["is_confirmed_night"] is True





