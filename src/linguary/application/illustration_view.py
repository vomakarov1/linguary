"""Read-only view projections (`DTO-01` and `DTO-02`) for optional illustration preparation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from linguary.application.context_builder import textual_blocks
from linguary.application.illustration_validation import (
    IllustrationAppearance,
    IllustrationAppearancePart,
    IllustrationVisualPartSource,
)
from linguary.application.ports.persistence import UnitOfWork
from linguary.domain import (
    CanonicalDocument,
    DocumentSection,
    TaskStatus,
    TaskType,
)
from linguary.domain.illustration_appearance import format_form_label
from linguary.domain.illustrations import (
    DEFAULT_ILLUSTRATION_POLICY,
    ILLUSTRATION_POLICY_VERSION,
    IllustrationGeneration,
    IllustrationGenerationState,
    IllustrationNotFoundError,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScope,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
    RegistryItem,
    accepted_chapter_section_ids,
    can_replace_illustration_generation,
    derive_chapter_state,
    executable_scopes,
    is_superseded_chapter_failure,
)

_REFERENCE_STAGES = frozenset(
    {
        IllustrationScopeStage.EXTRACT.value,
        IllustrationScopeStage.ALIAS.value,
        IllustrationScopeStage.DESIGN.value,
    }
)
_CHAPTER_STAGES = frozenset(
    {
        IllustrationScopeStage.FACT_SCOPE.value,
        IllustrationScopeStage.CANDIDATES.value,
        IllustrationScopeStage.SELECTION.value,
        IllustrationScopeStage.PROMPT.value,
        IllustrationScopeStage.CHAPTER.value,
    }
)
_ILLUSTRATION_TASK_TYPES = frozenset(
    {
        TaskType.PREPARE_ILLUSTRATION_REFERENCE,
        TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
    }
)
_SENSITIVE_DETAIL_KEYS = frozenset(
    {
        "raw_response",
        "raw_provider_response",
        "api_key",
        "authorization",
        "proxy_url",
        "secret",
        "headers",
    }
)


def _read_transaction(unit_of_work: UnitOfWork):
    """Open a read-only transaction when supported by the unit of work."""
    return getattr(unit_of_work, "read_transaction", unit_of_work.transaction)()


@dataclass(frozen=True, slots=True)
class IllustrationSettingsView:
    enabled: bool
    max_per_chapter: int
    style: str
    model_reference: str | None
    model_prompts: str | None
    model_extract: str | None = None
    model_alias: str | None = None
    model_design: str | None = None
    model_candidates: str | None = None
    model_selection: str | None = None
    model_prompt: str | None = None


@dataclass(frozen=True, slots=True)
class IllustrationDefaultsHintView:
    provider_ready: bool
    default_model: str | None
    max_calls_per_generation: int


@dataclass(frozen=True, slots=True)
class IllustrationSourceProgressView:
    expected_chapters: int
    ready_chapters: int
    skipped_sections: int
    blocking_section_id: str | None


@dataclass(frozen=True, slots=True)
class IllustrationRegistryProgressView:
    state: str
    reason_code: str | None
    completed_scopes: int
    total_scopes: int | None
    entities: int
    facts: int


@dataclass(frozen=True, slots=True)
class IllustrationChapterHeaderView:
    section_id: str
    order: int
    title: str
    state: str
    reason_code: str | None
    moment_count: int | None
    source_block_id: str | None


@dataclass(frozen=True, slots=True)
class IllustrationPaginationView:
    offset: int
    limit: int
    total: int
    next_offset: int | None
    previous_offset: int | None


@dataclass(frozen=True, slots=True)
class IllustrationAnchorView:
    block_id: str
    start: int
    end: int
    quote: str


@dataclass(frozen=True, slots=True)
class IllustrationAppearanceView:
    entity_id: str
    name_ru: str
    description_ru: str
    description_en: str
    fact_ids: tuple[str, ...]
    assumptions_ru: tuple[str, ...]
    form_key: str | None = None
    form_label: str | None = None
    visual_anchor_en: str | None = None
    parts: tuple[IllustrationAppearancePart, ...] = ()


@dataclass(frozen=True, slots=True)
class IllustrationMomentView:
    id: str
    scene_id: str
    title_ru: str
    reason_ru: str
    event_ru: str
    prompt_en: str
    insert_after_block_id: str
    source_block_id: str | None
    anchors: tuple[IllustrationAnchorView, ...]
    character_descriptions: tuple[IllustrationAppearanceView, ...]
    location_descriptions: tuple[IllustrationAppearanceView, ...]
    assumptions_ru: tuple[str, ...]
    caption_en: str = ""


@dataclass(frozen=True, slots=True)
class IllustrationSelectedChapterView:
    section_id: str
    title: str
    state: str
    reason_code: str | None
    zero_reason_ru: str | None
    moments: tuple[IllustrationMomentView, ...]


@dataclass(frozen=True, slots=True)
class IllustrationHistoryItemView:
    generation_id: str
    generation_number: int
    state: str
    settings_revision: int
    source_sha256: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class IllustrationCostBucketView:
    calls: int
    total_tokens: int | None
    cost_usd: str | None
    estimate_usd: None = None


@dataclass(frozen=True, slots=True)
class IllustrationCostsView:
    reference: IllustrationCostBucketView
    chapters: IllustrationCostBucketView
    total: IllustrationCostBucketView


@dataclass(frozen=True, slots=True)
class IllustrationView:
    book_id: str
    book_title: str
    enabled: bool
    settings_revision: int
    settings: IllustrationSettingsView
    defaults_hint: IllustrationDefaultsHintView
    active_generation_id: str | None
    viewed_generation_id: str | None
    is_current: bool
    is_history: bool
    state: str
    reason_code: str | None
    source_progress: IllustrationSourceProgressView
    registry_progress: IllustrationRegistryProgressView
    allowed_actions: tuple[str, ...]
    chapter_headers: tuple[IllustrationChapterHeaderView, ...]
    pagination: IllustrationPaginationView
    selected_chapter: IllustrationSelectedChapterView | None
    history: tuple[IllustrationHistoryItemView, ...]
    costs: IllustrationCostsView


@dataclass(frozen=True, slots=True)
class IllustrationRegistryItemView:
    kind: str
    item_key: str
    entity_id: str
    position_key: str
    summary_ru: str
    details: Mapping[str, Any]
    form_key: str | None = None
    form_label: str | None = None
    visual_anchor_en: str | None = None
    parts: tuple[IllustrationAppearancePart, ...] = ()


@dataclass(frozen=True, slots=True)
class IllustrationRegistryView:
    book_id: str
    generation_id: str | None
    is_current: bool
    items: tuple[IllustrationRegistryItemView, ...]
    pagination: IllustrationPaginationView


def _make_pagination(*, offset: int, limit: int, total: int) -> IllustrationPaginationView:
    next_offset = offset + limit if offset + limit < total else None
    previous_offset = max(0, min(offset, total) - limit) if offset > 0 and total > 0 else None
    return IllustrationPaginationView(
        offset=offset,
        limit=limit,
        total=total,
        next_offset=next_offset,
        previous_offset=previous_offset,
    )


def _is_content_section(document: CanonicalDocument, section: DocumentSection) -> bool:
    is_non_story = getattr(
        document,
        "is_non_story_section",
        getattr(document, "is_front_matter", lambda _s: False),
    )
    return (
        bool(textual_blocks(section))
        and not is_non_story(section)
        and not getattr(section, "is_notes_only", False)
    )


def _fallback_source_evaluation(
    tx: UnitOfWork,
    book_id: str,
    document: CanonicalDocument | None,
) -> dict[str, Any]:
    """Conservative source readiness check used before P2.T1 `IllustrationSource` is wired."""
    conditions = tx.work.latest_conditions(book_id)
    if conditions is None:
        return {
            "compatible": False,
            "reason_code": IllustrationReasonCode.SOURCE_INCOMPATIBLE.value,
            "source_sha256": None,
            "expected_chapters": 0,
            "ready_chapters": 0,
            "skipped_sections": 0,
            "blocking_section_id": None,
            "content_section_ids": (),
        }
    payload = conditions.payload
    staged = bool(payload.get("staged_analysis"))
    profile = str(payload.get("content_plan_profile") or "")
    if not staged or profile != "content-plan-v3":
        return {
            "compatible": False,
            "reason_code": IllustrationReasonCode.SOURCE_INCOMPATIBLE.value,
            "source_sha256": payload.get("source_digest"),
            "expected_chapters": 0,
            "ready_chapters": 0,
            "skipped_sections": 0,
            "blocking_section_id": None,
            "content_section_ids": (),
        }
    if document is None:
        return {
            "compatible": True,
            "reason_code": IllustrationReasonCode.NARRATIVE_MISSING.value,
            "source_sha256": payload.get("source_digest"),
            "expected_chapters": 0,
            "ready_chapters": 0,
            "skipped_sections": 0,
            "blocking_section_id": None,
            "content_section_ids": (),
        }
    content_sections = [s for s in document.ordered_sections if _is_content_section(document, s)]
    skipped = len(document.ordered_sections) - len(content_sections)
    passes = {
        p.section_id: p
        for p in tx.analyses.list_passes_for_book(book_id, scope_key="")
        if p.pass_kind.value == "narrative"
    }
    ready = 0
    blocking: str | None = None
    for sec in content_sections:
        if sec.id in passes:
            ready += 1
        elif blocking is None:
            blocking = sec.id
    reason_code: str | None = None
    if not content_sections:
        reason_code = IllustrationReasonCode.NO_CONTENT.value
    elif blocking is not None:
        tasks = tx.tasks.list_for_book(book_id)
        failed = any(
            t.task_type is TaskType.ANALYZE_CHAPTER
            and t.scope_id == blocking
            and t.status is TaskStatus.FAILED
            for t in tasks
        )
        reason_code = (
            IllustrationReasonCode.NARRATIVE_FAILED.value
            if failed
            else IllustrationReasonCode.NARRATIVE_MISSING.value
        )
    return {
        "compatible": True,
        "reason_code": reason_code,
        "source_sha256": payload.get("source_digest"),
        "expected_chapters": len(content_sections),
        "ready_chapters": ready,
        "skipped_sections": skipped,
        "blocking_section_id": blocking,
        "content_section_ids": tuple(s.id for s in content_sections),
    }


def _compute_costs(
    tx: UnitOfWork,
    book_id: str,
    generation_id: str | None,
) -> IllustrationCostsView:
    empty = IllustrationCostBucketView(calls=0, total_tokens=None, cost_usd=None, estimate_usd=None)
    if generation_id is None:
        return IllustrationCostsView(reference=empty, chapters=empty, total=empty)

    attempt_stages = dict(tx.illustrations.list_generation_attempt_ids(book_id, generation_id))
    if not attempt_stages:
        return IllustrationCostsView(reference=empty, chapters=empty, total=empty)

    logs = [
        entry
        for entry in tx.llm_calls.list_for_book(book_id)
        if entry.attempt_id is not None and entry.attempt_id in attempt_stages
    ]

    def _aggregate(entries: list[Any]) -> IllustrationCostBucketView:
        if not entries:
            return empty
        tokens_seen = False
        token_sum = 0
        cost_seen = False
        cost_sum = Decimal(0)
        for entry in entries:
            if entry.usage is not None and entry.usage.total_tokens is not None:
                tokens_seen = True
                token_sum += entry.usage.total_tokens
            if entry.cost is not None:
                cost_seen = True
                cost_sum += entry.cost
        return IllustrationCostBucketView(
            calls=len(entries),
            total_tokens=token_sum if tokens_seen else None,
            cost_usd=format(cost_sum, "f") if cost_seen else None,
            estimate_usd=None,
        )

    ref_logs = [e for e in logs if attempt_stages.get(e.attempt_id or "") in _REFERENCE_STAGES]
    ch_logs = [e for e in logs if attempt_stages.get(e.attempt_id or "") in _CHAPTER_STAGES]
    return IllustrationCostsView(
        reference=_aggregate(ref_logs),
        chapters=_aggregate(ch_logs),
        total=_aggregate(logs),
    )


def _registry_progress_for(
    tx: UnitOfWork,
    generation: IllustrationGeneration | None,
    scopes: tuple[IllustrationScope, ...],
) -> IllustrationRegistryProgressView:
    if generation is None:
        return IllustrationRegistryProgressView(
            state="not_started",
            reason_code=None,
            completed_scopes=0,
            total_scopes=None,
            entities=0,
            facts=0,
        )
    ref_scopes = [s for s in scopes if s.stage.value in _REFERENCE_STAGES]
    _, entity_count = tx.illustrations.query_registry_items(
        generation.id, kind=IllustrationRegistryKind.ENTITY, offset=0, limit=1
    )
    _, fact_count = tx.illustrations.query_registry_items(
        generation.id, kind=IllustrationRegistryKind.FACT, offset=0, limit=1
    )
    active_ref = [s for s in ref_scopes if s.state is not IllustrationScopeState.SPLIT]
    completed = sum(1 for s in active_ref if s.state is IllustrationScopeState.ACCEPTED)
    total = len(active_ref) if active_ref else None

    if generation.state is IllustrationGenerationState.SKIPPED:
        return IllustrationRegistryProgressView(
            state="skipped",
            reason_code=generation.reason_code,
            completed_scopes=completed,
            total_scopes=total,
            entities=entity_count,
            facts=fact_count,
        )
    if generation.registry_sha256 is not None:
        return IllustrationRegistryProgressView(
            state="ready",
            reason_code=None,
            completed_scopes=completed,
            total_scopes=total if total is not None else 0,
            entities=entity_count,
            facts=fact_count,
        )
    failed = next((s for s in active_ref if s.state is IllustrationScopeState.FAILED), None)
    stopped = generation.reason_code == IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value
    if stopped or failed is not None:
        return IllustrationRegistryProgressView(
            state="failed",
            reason_code=generation.reason_code if stopped else failed.reason_code if failed else None,
            completed_scopes=completed,
            total_scopes=total,
            entities=entity_count,
            facts=fact_count,
        )
    if any(s.state is IllustrationScopeState.RUNNING for s in active_ref):
        return IllustrationRegistryProgressView(
            state="running",
            reason_code=None,
            completed_scopes=completed,
            total_scopes=total,
            entities=entity_count,
            facts=fact_count,
        )
    if any(s.state is IllustrationScopeState.PENDING for s in active_ref):
        return IllustrationRegistryProgressView(
            state="queued",
            reason_code=None,
            completed_scopes=completed,
            total_scopes=total,
            entities=entity_count,
            facts=fact_count,
        )
    if generation.state is IllustrationGenerationState.WAITING_SOURCE:
        return IllustrationRegistryProgressView(
            state="waiting_source",
            reason_code=generation.reason_code,
            completed_scopes=completed,
            total_scopes=total,
            entities=entity_count,
            facts=fact_count,
        )
    return IllustrationRegistryProgressView(
        state="not_started",
        reason_code=None,
        completed_scopes=completed,
        total_scopes=total,
        entities=entity_count,
        facts=fact_count,
    )


def _block_map(document: CanonicalDocument | None) -> dict[str, str]:
    if document is None:
        return {}
    return {
        block.id: block.text
        for section in document.ordered_sections
        for block in section.ordered_blocks
    }


def _first_textual_block_id(section: DocumentSection | None) -> str | None:
    if section is None:
        return None
    blocks = textual_blocks(section)
    return blocks[0].id if blocks else None


def _section_matches_manifest(
    section: DocumentSection | None,
    generation: IllustrationGeneration | None,
) -> bool:
    if section is None:
        return False
    if generation is None or generation.manifest is None:
        return True
    manifest_sections = generation.manifest.get("sections")
    if not isinstance(manifest_sections, (list, tuple)):
        return True
    for entry in manifest_sections:
        if isinstance(entry, Mapping) and entry.get("section_id") == section.id:
            expected_blocks = entry.get("block_digests")
            if isinstance(expected_blocks, Mapping):
                actual_texts = {b.id: b.text for b in section.ordered_blocks}
                from linguary.domain.content_plan import canonical_sha

                for blk_id, digest in expected_blocks.items():
                    if blk_id not in actual_texts or canonical_sha(actual_texts[blk_id]) != digest:
                        return False
            return True
    return False


def _moment_source_block_id(
    anchors: tuple[IllustrationAnchorView, ...],
    blocks_by_id: Mapping[str, str],
) -> str | None:
    if not anchors:
        return None
    for anchor in anchors:
        text = blocks_by_id.get(anchor.block_id)
        if text is None or text[anchor.start : anchor.end] != anchor.quote:
            return None
    return anchors[0].block_id


def _attach_source_block(
    src: IllustrationVisualPartSource,
    blocks_by_id: Mapping[str, str],
) -> IllustrationVisualPartSource:
    if not src.block_id:
        return replace(src, source_block_id=None)
    text = blocks_by_id.get(src.block_id)
    if text is None:
        return replace(src, source_block_id=None)
    if src.start is not None and src.end is not None and src.quote is not None:
        if src.start < 0 or src.end < src.start or text[src.start : src.end] != src.quote:
            return replace(src, source_block_id=None)
    return replace(src, source_block_id=src.block_id)


def _decode_visual_parts(
    raw_parts: Any,
    blocks_by_id: Mapping[str, str],
    *,
    facts_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[IllustrationAppearancePart, ...]:
    if not isinstance(raw_parts, (list, tuple)):
        return ()
    parts: list[IllustrationAppearancePart] = []
    for raw in raw_parts:
        if not isinstance(raw, Mapping):
            continue
        parsed = IllustrationAppearancePart.from_dict(raw)
        if parsed.sources:
            raw_sources = parsed.sources
        elif facts_by_id is not None and parsed.fact_ids:
            raw_sources = tuple(
                IllustrationVisualPartSource.from_dict({**fact, "fact_id": fid})
                if (fact := facts_by_id.get(fid)) is not None
                else IllustrationVisualPartSource(fact_id=fid)
                for fid in parsed.fact_ids
            )
        else:
            raw_sources = ()
        sources = tuple(_attach_source_block(src, blocks_by_id) for src in raw_sources)
        parts.append(replace(parsed, sources=sources))
    return tuple(parts)


def _decode_appearance(
    raw: Mapping[str, Any],
    blocks_by_id: Mapping[str, str],
) -> IllustrationAppearanceView:
    parsed = IllustrationAppearance.from_dict(raw)
    parts = tuple(
        replace(
            part,
            sources=tuple(_attach_source_block(src, blocks_by_id) for src in part.sources),
        )
        for part in parsed.parts
    )
    return IllustrationAppearanceView(
        entity_id=parsed.entity_id,
        name_ru=parsed.name_ru,
        description_ru=parsed.description_ru,
        description_en=parsed.description_en,
        fact_ids=parsed.fact_ids,
        assumptions_ru=parsed.assumptions_ru,
        form_key=parsed.form_key,
        form_label=parsed.form_label,
        visual_anchor_en=parsed.visual_anchor_en,
        parts=parts,
    )


def _decode_moments(
    payload: Mapping[str, Any] | None,
    blocks_by_id: Mapping[str, str],
) -> tuple[str | None, tuple[IllustrationMomentView, ...]]:
    if not isinstance(payload, Mapping):
        return None, ()
    zero_reason = payload.get("zero_reason_ru")
    zero_reason_ru = str(zero_reason) if isinstance(zero_reason, str) and zero_reason.strip() else None
    raw_moments = payload.get("moments")
    if not isinstance(raw_moments, (list, tuple)):
        return zero_reason_ru, ()
    moments: list[IllustrationMomentView] = []
    for item in raw_moments:
        if not isinstance(item, Mapping):
            continue
        anchors = tuple(
            IllustrationAnchorView(
                block_id=str(a["block_id"]),
                start=int(a["start"]),
                end=int(a["end"]),
                quote=str(a["quote"]),
            )
            for a in (item.get("anchors") or ())
            if isinstance(a, Mapping)
        )
        chars = tuple(
            _decode_appearance(c, blocks_by_id)
            for c in (item.get("character_descriptions") or ())
            if isinstance(c, Mapping)
        )
        locs = tuple(
            _decode_appearance(loc, blocks_by_id)
            for loc in (item.get("location_descriptions") or ())
            if isinstance(loc, Mapping)
        )
        moments.append(
            IllustrationMomentView(
                id=str(item["id"]),
                scene_id=str(item["scene_id"]),
                title_ru=str(item["title_ru"]),
                reason_ru=str(item["reason_ru"]),
                event_ru=str(item["event_ru"]),
                prompt_en=str(item["prompt_en"]),
                insert_after_block_id=str(item["insert_after_block_id"]),
                source_block_id=_moment_source_block_id(anchors, blocks_by_id),
                anchors=anchors,
                character_descriptions=chars,
                location_descriptions=locs,
                assumptions_ru=tuple(str(x) for x in (item.get("assumptions_ru") or ())),
                caption_en=str(item.get("caption_en") or ""),
            )
        )
    return zero_reason_ru, tuple(moments)


def _is_book_paused(tx: UnitOfWork, book_id: str) -> bool:
    """Check whether the book is currently paused via work bindings."""
    try:
        is_paused = getattr(tx.work, "is_book_paused", None)
        if callable(is_paused):
            return bool(is_paused(book_id))
        conditions = tx.work.latest_conditions(book_id)
        if conditions is not None and bool(conditions.payload.get("paused")):
            return True
    except Exception:
        return False
    return False


def _sanitize_details(payload: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if str(key).lower() in _SENSITIVE_DETAIL_KEYS:
            continue
        if isinstance(value, Mapping):
            out[str(key)] = _sanitize_details(value)
        elif isinstance(value, (list, tuple)):
            out[str(key)] = [
                _sanitize_details(v) if isinstance(v, Mapping) else v for v in value
            ]
        else:
            out[str(key)] = value
    return out


_ALIAS_VERDICT_LABELS_RU: Mapping[str, str] = {
    "same_entity": "один и тот же образ",
    "different": "разные образы",
    "unknown": "связь не подтверждена",
}


def _registry_summary_ru(item: RegistryItem) -> str:
    payload = item.payload
    for key in ("summary_ru", "description_ru", "name_ru", "canonical_name", "name"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if item.kind is IllustrationRegistryKind.ALIAS_DECISION:
        verdict = payload.get("verdict")
        if isinstance(verdict, str) and verdict:
            verdict_ru = _ALIAS_VERDICT_LABELS_RU.get(verdict, verdict)
            return f"Решение об алиасе: {verdict_ru}"
    return item.item_key


def _entity_display_name(payload: Mapping[str, Any]) -> str | None:
    for key in ("glossary_translation_ru", "canonical_name", "name_ru", "name"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _entity_form_class_by_key(payload: Mapping[str, Any]) -> dict[str, str]:
    raw_forms = payload.get("forms")
    if not isinstance(raw_forms, (list, tuple)):
        return {}
    result: dict[str, str] = {}
    for form in raw_forms:
        if not isinstance(form, Mapping):
            continue
        fk = form.get("form_key")
        fc = form.get("form_class_en")
        if isinstance(fk, str) and fk.strip() and isinstance(fc, str) and fc.strip():
            result.setdefault(fk.strip(), fc.strip())
    return result


def _design_v2_summary_ru(
    item: RegistryItem,
    entity_name: str | None,
    form_key: str | None,
    form_label: str | None = None,
) -> str:
    label = (
        form_label
        or format_form_label(
            str(item.payload.get("family") or ""),
            str(item.payload.get("form_class_en") or ""),
            str(item.payload.get("age_band") or ""),
        )
        or form_key
    )
    if entity_name and label:
        return f"{entity_name} — {label}"
    if entity_name:
        return entity_name
    if label:
        return f"Облик: {label}"
    return item.item_key


def _load_registry_lookup(
    tx: UnitOfWork,
    generation_id: str,
    *,
    kind: IllustrationRegistryKind,
    needed_keys: set[str],
    existing_rows: tuple[RegistryItem, ...],
    key_fn: Callable[[RegistryItem], str],
    lookup_by: Literal["item_key", "entity_id"] = "item_key",
    entity_id: str | None = None,
) -> dict[str, Mapping[str, Any]]:
    found: dict[str, Mapping[str, Any]] = {
        key_fn(row): row.payload
        for row in existing_rows
        if row.kind is kind and key_fn(row) in needed_keys
    }
    missing = needed_keys - found.keys()
    if not missing:
        return found
    batch_fn = getattr(tx.illustrations, "list_registry_items_by_keys", None)
    if callable(batch_fn):
        if lookup_by == "entity_id":
            fetched = batch_fn(
                generation_id,
                kind=kind,
                entity_ids=tuple(missing),
                entity_id=entity_id,
            )
        else:
            fetched = batch_fn(
                generation_id,
                kind=kind,
                item_keys=tuple(missing),
                entity_id=entity_id,
            )
        for row in fetched:
            k = key_fn(row)
            if k in missing:
                found[k] = row.payload
        return found
    scan_offset = 0
    while True:
        page, scan_total = tx.illustrations.query_registry_items(
            generation_id,
            entity_id=entity_id,
            kind=kind,
            offset=scan_offset,
            limit=200,
        )
        for row in page:
            k = key_fn(row)
            if k in needed_keys:
                found[k] = row.payload
        scan_offset += len(page)
        if not page or scan_offset >= scan_total or needed_keys <= found.keys():
            break
    return found


def _load_block_texts(
    tx: UnitOfWork,
    book_id: str,
    block_ids: set[str],
) -> dict[str, str]:
    if not block_ids:
        return {}
    targeted = getattr(tx.documents, "get_block_texts", None)
    if callable(targeted):
        return dict(targeted(book_id, tuple(block_ids)))
    return _block_map(tx.documents.get(book_id))


def build_illustration_view(
    unit_of_work: UnitOfWork,
    book_id: str,
    *,
    offset: int = 0,
    limit: int = 10,
    section_id: str | None = None,
    generation_id: str | None = None,
    provider_ready: bool = False,
    default_model: str | None = None,
    source_snapshot_fn: Callable[[Any, str], Any] | None = None,
    is_book_paused_fn: Callable[[Any, str], bool] | None = None,
) -> IllustrationView:
    """Build `DTO-01` (`IllustrationView`) strictly inside a read-only transaction."""
    with _read_transaction(unit_of_work) as tx:
        book = tx.books.get(book_id)
        if book is None:
            raise IllustrationNotFoundError(
                IllustrationReasonCode.BOOK_NOT_FOUND,
                f"книга {book_id} не найдена",
            )
        document = tx.documents.get(book_id)
        head = tx.illustrations.get_head(book_id)
        effective_settings: IllustrationSettings = head.effective_settings
        active_generation_id = head.active_generation_id

        viewed_generation: IllustrationGeneration | None = None
        if generation_id is not None:
            viewed_generation = tx.illustrations.get_generation(book_id, generation_id)
            if viewed_generation is None:
                raise IllustrationNotFoundError(
                    IllustrationReasonCode.GENERATION_NOT_FOUND,
                    f"поколение иллюстраций {generation_id} не найдено",
                )
        elif active_generation_id is not None:
            viewed_generation = tx.illustrations.get_generation(book_id, active_generation_id)

        viewed_generation_id = viewed_generation.id if viewed_generation is not None else None
        is_history = viewed_generation_id is not None and viewed_generation_id != active_generation_id
        displayed_settings: IllustrationSettings = effective_settings
        if is_history and viewed_generation is not None:
            get_settings_fn = getattr(tx.illustrations, "get_settings", None)
            if callable(get_settings_fn):
                hist_rev = get_settings_fn(book_id, viewed_generation.settings_id)
                if hist_rev is not None:
                    displayed_settings = hist_rev.settings

        # Evaluate current source readiness (either via P2.T1 IllustrationSource or fallback).
        if source_snapshot_fn is not None:
            snap = source_snapshot_fn(tx, book_id)
            source_compatible = bool(snap.compatible)
            source_reason_code = snap.reason_code
            source_sha256 = snap.source_sha256
            source_manifest_sha = snap.manifest_sha256
            expected_chapters = snap.expected_chapters
            ready_chapters = snap.ready_chapters
            skipped_sections = snap.skipped_sections
            blocking_section_id = snap.blocking_section_id
            content_section_ids = snap.content_section_ids
        else:
            eval_info = _fallback_source_evaluation(tx, book_id, document)
            source_compatible = bool(eval_info["compatible"])
            source_reason_code = eval_info["reason_code"]
            source_sha256 = eval_info["source_sha256"]
            source_manifest_sha = None
            expected_chapters = eval_info["expected_chapters"]
            ready_chapters = eval_info["ready_chapters"]
            skipped_sections = eval_info["skipped_sections"]
            blocking_section_id = eval_info["blocking_section_id"]
            content_section_ids = eval_info["content_section_ids"]

        list_summaries_fn = getattr(tx.illustrations, "list_scope_summaries", None)
        scopes: tuple[IllustrationScope, ...] = (
            (
                list_summaries_fn(viewed_generation.id)
                if callable(list_summaries_fn)
                else tx.illustrations.list_scopes(viewed_generation.id)
            )
            if viewed_generation is not None
            else ()
        )

        # Check active generation dependency compatibility.
        deps_compatible = False
        stale_reason: str | None = None
        if viewed_generation is not None and not is_history:
            if viewed_generation.state is IllustrationGenerationState.REVOKED:
                stale_reason = viewed_generation.reason_code or IllustrationReasonCode.SETTINGS_CHANGED.value
            elif head.settings_id is not None and viewed_generation.settings_id != head.settings_id:
                stale_reason = IllustrationReasonCode.SETTINGS_CHANGED.value
            elif not source_compatible:
                stale_reason = source_reason_code or IllustrationReasonCode.SOURCE_INCOMPATIBLE.value
            elif source_sha256 is not None and viewed_generation.source_sha256 != source_sha256:
                stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value
            elif viewed_generation.manifest_sha256 is not None and (
                (source_snapshot_fn is not None and viewed_generation.manifest_sha256 != source_manifest_sha)
                or (
                    source_snapshot_fn is None
                    and source_manifest_sha is not None
                    and viewed_generation.manifest_sha256 != source_manifest_sha
                )
            ):
                stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value
            else:
                deps_compatible = True

        is_current = viewed_generation is not None and not is_history and deps_compatible

        stopped = (
            viewed_generation is not None
            and viewed_generation.reason_code == IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value
        )
        stopped_sections = (
            set(viewed_generation.requested_sections)
            if stopped and viewed_generation is not None
            else set()
        )
        # Paginated chapter headers (no payloads fetched for non-selected chapters).
        header_rows, total_headers = tx.illustrations.get_chapter_header_page(
            book_id,
            viewed_generation_id,
            offset=offset,
            limit=limit,
        )
        doc_sections_by_id = (
            {s.id: s for s in document.ordered_sections} if document is not None else {}
        )
        blocks_by_id = _block_map(document)

        chapter_headers = tuple(
            IllustrationChapterHeaderView(
                section_id=row.section_id,
                order=row.order,
                title=row.title,
                state="failed" if row.state == "not_started" and row.section_id in stopped_sections else row.state,
                reason_code=(
                    IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value
                    if row.state == "not_started" and row.section_id in stopped_sections
                    else row.reason_code
                ),
                moment_count=row.moment_count,
                source_block_id=(
                    _first_textual_block_id(doc_sections_by_id.get(row.section_id))
                    if (
                        not is_history
                        and _section_matches_manifest(
                            doc_sections_by_id.get(row.section_id), viewed_generation
                        )
                    )
                    else None
                ),
            )
            for row in header_rows
        )

        exec_scopes = executable_scopes(scopes)

        # Selected chapter validation & projection (load payload only for this one section).
        selected_chapter: IllustrationSelectedChapterView | None = None
        if section_id is not None:
            chapter_scopes = [
                s for s in scopes if s.stage is IllustrationScopeStage.CHAPTER
            ]
            matched_scope = next(
                (s for s in chapter_scopes if s.section_id == section_id), None
            )
            if matched_scope is not None:
                full_scope = (
                    tx.illustrations.get_scope(matched_scope.id)
                    if matched_scope.payload is None
                    else matched_scope
                ) or matched_scope
                zero_reason_ru, moments = _decode_moments(full_scope.payload, blocks_by_id)
                child_states = [
                    (s.state, s.reason_code)
                    for s in exec_scopes
                    if s.section_id == section_id
                ]
                sec_state, sec_reason = derive_chapter_state(
                    full_scope.state,
                    full_scope.reason_code,
                    child_states,
                )
                selected_chapter = IllustrationSelectedChapterView(
                    section_id=section_id,
                    title=full_scope.section_title or "",
                    state=sec_state,
                    reason_code=sec_reason,
                    zero_reason_ru=zero_reason_ru,
                    moments=moments,
                )
            elif viewed_generation is not None and viewed_generation.manifest is not None:
                manifest_secs = viewed_generation.manifest.get("sections") or ()
                found_meta = next(
                    (
                        s
                        for s in manifest_secs
                        if isinstance(s, Mapping) and s.get("section_id") == section_id
                    ),
                    None,
                )
                if found_meta is None:
                    raise IllustrationNotFoundError(
                        IllustrationReasonCode.SECTION_NOT_FOUND,
                        f"глава {section_id} не найдена в поколении",
                    )
                if bool(found_meta.get("skipped")):
                    sec_state = "skipped"
                    sec_reason = (
                        str(found_meta["skip_reason"])
                        if found_meta.get("skip_reason") is not None
                        else None
                    )
                elif section_id in stopped_sections:
                    sec_state = "failed"
                    sec_reason = IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value
                elif section_id in set(viewed_generation.requested_sections):
                    sec_state = (
                        "waiting_source"
                        if viewed_generation.state is IllustrationGenerationState.WAITING_SOURCE
                        else "queued"
                    )
                    sec_reason = viewed_generation.reason_code
                else:
                    sec_state = "not_started"
                    sec_reason = None
                selected_chapter = IllustrationSelectedChapterView(
                    section_id=section_id,
                    title=str(found_meta.get("title") or ""),
                    state=sec_state,
                    reason_code=sec_reason,
                    zero_reason_ru=None,
                    moments=(),
                )
            elif (
                viewed_generation is not None
                and chapter_scopes
                and not all(
                    s.section_id in doc_sections_by_id
                    for s in chapter_scopes
                    if s.section_id is not None
                )
            ):
                raise IllustrationNotFoundError(
                    IllustrationReasonCode.SECTION_NOT_FOUND,
                    f"глава {section_id} не найдена в поколении",
                )
            else:
                doc_sec = doc_sections_by_id.get(section_id)
                if doc_sec is None:
                    raise IllustrationNotFoundError(
                        IllustrationReasonCode.SECTION_NOT_FOUND,
                        f"глава {section_id} не найдена в книге {book_id}",
                    )
                selected_chapter = IllustrationSelectedChapterView(
                    section_id=section_id,
                    title=doc_sec.title,
                    state="failed" if section_id in stopped_sections else "not_started",
                    reason_code=(
                        IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value
                        if section_id in stopped_sections else None
                    ),
                    zero_reason_ru=None,
                    moments=(),
                )

        registry_progress = _registry_progress_for(tx, viewed_generation, scopes)
        history_rows = tx.illustrations.list_history(book_id, limit=10)
        history = tuple(
            IllustrationHistoryItemView(
                generation_id=h.generation_id,
                generation_number=h.generation_number,
                state=h.state.value,
                settings_revision=h.settings_revision,
                source_sha256=h.source_sha256,
                created_at=h.created_at,
            )
            for h in history_rows
        )
        costs = _compute_costs(tx, book_id, viewed_generation_id)

        # Book pause check.
        paused = (
            is_book_paused_fn(tx, book_id)
            if is_book_paused_fn is not None
            else _is_book_paused(tx, book_id)
        )

        # Compute top-level state and reason_code per DTO-01 priority rules.
        accepted_sections = accepted_chapter_section_ids(scopes)
        failed_scope = next(
            (
                s
                for s in exec_scopes
                if s.state is IllustrationScopeState.FAILED
                and not is_superseded_chapter_failure(s, accepted_sections)
            ),
            None,
        ) or next(
            (
                s
                for s in scopes
                if s.state is IllustrationScopeState.FAILED
                and not is_superseded_chapter_failure(s, accepted_sections)
            ),
            None,
        )
        has_running = any(s.state is IllustrationScopeState.RUNNING for s in exec_scopes)
        has_pending = any(s.state is IllustrationScopeState.PENDING for s in exec_scopes)
        has_unfinished_work = has_running or has_pending or (
            viewed_generation is not None
            and failed_scope is None
            and viewed_generation.state
            in {
                IllustrationGenerationState.WAITING_SOURCE,
                IllustrationGenerationState.QUEUED,
                IllustrationGenerationState.RUNNING,
            }
        )

        if is_history:
            state = "stale"
            reason_code = (
                viewed_generation.reason_code
                if viewed_generation is not None and viewed_generation.reason_code
                else IllustrationReasonCode.SETTINGS_CHANGED.value
            )
        elif viewed_generation is not None and not deps_compatible:
            state = "stale"
            reason_code = stale_reason
        elif stopped:
            state = "failed"
            reason_code = IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value
        elif not effective_settings.enabled:
            state = "disabled"
            reason_code = IllustrationReasonCode.CHANNEL_DISABLED.value
        elif viewed_generation is None:
            if not source_compatible:
                state = "needs_analysis"
                reason_code = source_reason_code or IllustrationReasonCode.SOURCE_INCOMPATIBLE.value
            else:
                state = "not_started"
                reason_code = None
        elif viewed_generation.state is IllustrationGenerationState.SKIPPED:
            state = "skipped"
            reason_code = viewed_generation.reason_code or IllustrationReasonCode.NO_CONTENT.value
        elif paused and has_unfinished_work:
            state = "paused"
            reason_code = IllustrationReasonCode.BOOK_PAUSED.value
        elif has_running:
            state = "running"
            reason_code = None
        elif has_pending:
            state = "queued"
            reason_code = None
        elif failed_scope is not None or viewed_generation.state is IllustrationGenerationState.FAILED:
            state = "failed"
            reason_code = (
                failed_scope.reason_code
                if failed_scope is not None
                else viewed_generation.reason_code
            )
        elif viewed_generation.state is IllustrationGenerationState.READY:
            state = "ready"
            reason_code = None
        elif viewed_generation.state is IllustrationGenerationState.RUNNING:
            state = "running"
            reason_code = None
        elif viewed_generation.state is IllustrationGenerationState.QUEUED:
            state = "queued"
            reason_code = None
        else:
            state = "waiting_source"
            reason_code = source_reason_code or viewed_generation.reason_code

        # Exact allowed_actions matrix per DTO-01.
        legacy_generation = (
            viewed_generation is not None
            and is_current
            and effective_settings.policy.policy_version != ILLUSTRATION_POLICY_VERSION
        )
        actions: list[str] = ["save_settings"]
        if not is_history and effective_settings.enabled:
            if source_compatible and state != "needs_analysis" and not legacy_generation:
                if viewed_generation is None:
                    actions.append("prepare")
                elif state == "stale":
                    actions.append("prepare")
                else:
                    requested_set = set(viewed_generation.requested_sections)
                    has_unrequested = any(sid not in requested_set for sid in content_section_ids)
                    if has_unrequested and state not in {"skipped"}:
                        actions.append("prepare")
            if viewed_generation is not None and is_current:
                max_calls = effective_settings.policy.max_calls_per_generation
                has_retryable = any(
                    s.is_retryable_failure
                    and not is_superseded_chapter_failure(s, accepted_sections)
                    for s in exec_scopes
                )
                if (
                    not legacy_generation
                    and not stopped
                    and has_retryable
                    and (viewed_generation.calls_reserved + viewed_generation.calls_sent) < max_calls
                ):
                    actions.append("retry")
            if (
                viewed_generation is not None
                and is_current
                and source_compatible
                and (
                    can_replace_illustration_generation(viewed_generation, scopes)
                    or (
                        legacy_generation
                        and viewed_generation.state is not IllustrationGenerationState.SKIPPED
                    )
                )
            ):
                actions.append("new_generation")
        actions.append("refresh")

        max_calls_hint = effective_settings.policy.max_calls_per_generation
        if head.settings_revision is None:
            max_calls_hint = DEFAULT_ILLUSTRATION_POLICY.max_calls_per_generation

        return IllustrationView(
            book_id=book_id,
            book_title=book.metadata.title,
            enabled=effective_settings.enabled,
            settings_revision=head.revision_number,
            settings=IllustrationSettingsView(
                enabled=displayed_settings.enabled,
                max_per_chapter=displayed_settings.max_per_chapter,
                style=displayed_settings.style,
                model_reference=displayed_settings.model_reference,
                model_prompts=displayed_settings.model_prompts,
                model_extract=displayed_settings.model_extract,
                model_alias=displayed_settings.model_alias,
                model_design=displayed_settings.model_design,
                model_candidates=displayed_settings.model_candidates,
                model_selection=displayed_settings.model_selection,
                model_prompt=displayed_settings.model_prompt,
            ),
            defaults_hint=IllustrationDefaultsHintView(
                provider_ready=provider_ready,
                default_model=default_model,
                max_calls_per_generation=max_calls_hint,
            ),
            active_generation_id=active_generation_id,
            viewed_generation_id=viewed_generation_id,
            is_current=is_current,
            is_history=is_history,
            state=state,
            reason_code=reason_code,
            source_progress=IllustrationSourceProgressView(
                expected_chapters=expected_chapters,
                ready_chapters=ready_chapters,
                skipped_sections=skipped_sections,
                blocking_section_id=blocking_section_id,
            ),
            registry_progress=registry_progress,
            allowed_actions=tuple(actions),
            chapter_headers=chapter_headers,
            pagination=_make_pagination(offset=offset, limit=limit, total=total_headers),
            selected_chapter=selected_chapter,
            history=history,
            costs=costs,
        )


_DEFAULT_VISIBLE_REGISTRY_KINDS: tuple[IllustrationRegistryKind, ...] = (
    IllustrationRegistryKind.ENTITY,
    IllustrationRegistryKind.FACT,
    IllustrationRegistryKind.DESIGN,
)


def build_illustration_registry_view(
    unit_of_work: UnitOfWork,
    book_id: str,
    *,
    generation_id: str | None = None,
    entity_id: str | None = None,
    kind: IllustrationRegistryKind | None = None,
    offset: int = 0,
    limit: int = 50,
    source_snapshot_fn: Callable[[Any, str], Any] | None = None,
) -> IllustrationRegistryView:
    """Build read-only `DTO-02` (`IllustrationRegistryView`) strictly inside a read-only transaction."""
    with _read_transaction(unit_of_work) as tx:
        book = tx.books.get(book_id)
        if book is None:
            raise IllustrationNotFoundError(
                IllustrationReasonCode.BOOK_NOT_FOUND,
                f"книга {book_id} не найдена",
            )
        head = tx.illustrations.get_head(book_id)
        target_generation: IllustrationGeneration | None = None
        if generation_id is not None:
            target_generation = tx.illustrations.get_generation(book_id, generation_id)
            if target_generation is None:
                raise IllustrationNotFoundError(
                    IllustrationReasonCode.GENERATION_NOT_FOUND,
                    f"поколение иллюстраций {generation_id} не найдено",
                )
        elif head.active_generation_id is not None:
            target_generation = tx.illustrations.get_generation(book_id, head.active_generation_id)

        if target_generation is None:
            return IllustrationRegistryView(
                book_id=book_id,
                generation_id=None,
                is_current=False,
                items=(),
                pagination=_make_pagination(offset=offset, limit=limit, total=0),
            )

        is_current = (
            target_generation.id == head.active_generation_id
            and target_generation.state is not IllustrationGenerationState.REVOKED
            and (head.settings_id is None or target_generation.settings_id == head.settings_id)
        )
        if is_current and source_snapshot_fn is not None:
            snap = source_snapshot_fn(tx, book_id)
            if not snap.compatible:
                is_current = False
            elif snap.source_sha256 is not None and target_generation.source_sha256 != snap.source_sha256:
                is_current = False
            elif (
                target_generation.manifest_sha256 is not None
                and snap.manifest_sha256 is not None
                and target_generation.manifest_sha256 != snap.manifest_sha256
            ):
                is_current = False

        if kind is None:
            try:
                rows, total = tx.illustrations.query_registry_items(
                    target_generation.id,
                    entity_id=entity_id,
                    kind=None,
                    kinds=_DEFAULT_VISIBLE_REGISTRY_KINDS,
                    offset=offset,
                    limit=limit,
                )
            except TypeError:
                rows, total = tx.illustrations.query_registry_items(
                    target_generation.id,
                    entity_id=entity_id,
                    kind=None,
                    offset=offset,
                    limit=limit,
                )
        else:
            rows, total = tx.illustrations.query_registry_items(
                target_generation.id,
                entity_id=entity_id,
                kind=kind,
                offset=offset,
                limit=limit,
            )
        v2_design_rows = tuple(
            row
            for row in rows
            if row.kind is IllustrationRegistryKind.DESIGN and row.payload.get("schema_version") == 2
        )
        blocks_by_id: dict[str, str] = {}
        facts_by_id: dict[str, Mapping[str, Any]] = {}
        entity_names_by_id: dict[str, str] = {}
        entity_form_classes: dict[tuple[str, str], str] = {}
        if v2_design_rows:
            needed_entity_ids = {row.entity_id for row in v2_design_rows}
            needed_fact_ids: set[str] = set()
            needed_block_ids: set[str] = set()
            for row in v2_design_rows:
                raw_parts = row.payload.get("parts")
                if not isinstance(raw_parts, (list, tuple)):
                    continue
                for part in raw_parts:
                    if not isinstance(part, Mapping):
                        continue
                    raw_fids = part.get("fact_ids")
                    if isinstance(raw_fids, (list, tuple)):
                        for fid in raw_fids:
                            if fid is not None:
                                needed_fact_ids.add(str(fid))
                    raw_sources = part.get("sources")
                    if isinstance(raw_sources, (list, tuple)):
                        for src in raw_sources:
                            if isinstance(src, Mapping):
                                raw_bid = src.get("block_id")
                                if raw_bid is not None and str(raw_bid).strip():
                                    needed_block_ids.add(str(raw_bid).strip())
            entity_payloads = _load_registry_lookup(
                tx,
                target_generation.id,
                kind=IllustrationRegistryKind.ENTITY,
                needed_keys=needed_entity_ids,
                existing_rows=rows,
                key_fn=lambda r: r.entity_id,
                lookup_by="entity_id",
                entity_id=entity_id,
            )
            for eid, ent_payload in entity_payloads.items():
                if (name := _entity_display_name(ent_payload)) is not None:
                    entity_names_by_id[eid] = name
                for fk, fc in _entity_form_class_by_key(ent_payload).items():
                    entity_form_classes[(eid, fk)] = fc
            if needed_fact_ids:
                facts_by_id = _load_registry_lookup(
                    tx,
                    target_generation.id,
                    kind=IllustrationRegistryKind.FACT,
                    needed_keys=needed_fact_ids,
                    existing_rows=rows,
                    key_fn=lambda r: r.item_key,
                    lookup_by="item_key",
                    entity_id=entity_id,
                )
                for fact_payload in facts_by_id.values():
                    raw_bid = fact_payload.get("block_id")
                    if raw_bid is not None and str(raw_bid).strip():
                        needed_block_ids.add(str(raw_bid).strip())
            if needed_block_ids:
                blocks_by_id = _load_block_texts(tx, book_id, needed_block_ids)

        items_list: list[IllustrationRegistryItemView] = []
        for row in rows:
            if row.kind is IllustrationRegistryKind.DESIGN and row.payload.get("schema_version") == 2:
                raw_form = row.payload.get("form_key")
                form_key = str(raw_form).strip() or None if raw_form is not None else None
                form_class_en = str(row.payload.get("form_class_en") or "").strip() or (
                    entity_form_classes.get((row.entity_id, form_key)) if form_key else None
                )
                form_label = format_form_label(
                    str(row.payload.get("family") or ""),
                    form_class_en,
                    str(row.payload.get("age_band") or ""),
                )
                raw_anchor = row.payload.get("visual_anchor_en")
                visual_anchor_en = (
                    str(raw_anchor).strip() or None if raw_anchor is not None else None
                )
                parts = _decode_visual_parts(
                    row.payload.get("parts"), blocks_by_id, facts_by_id=facts_by_id
                )
                summary_ru = _design_v2_summary_ru(
                    row, entity_names_by_id.get(row.entity_id), form_key, form_label
                )
            else:
                form_key = None
                form_label = None
                visual_anchor_en = None
                parts = ()
                summary_ru = _registry_summary_ru(row)
            items_list.append(
                IllustrationRegistryItemView(
                    kind=row.kind.value,
                    item_key=row.item_key,
                    entity_id=row.entity_id,
                    position_key=row.position_key,
                    summary_ru=summary_ru,
                    details=_sanitize_details(row.payload),
                    form_key=form_key,
                    form_label=form_label,
                    visual_anchor_en=visual_anchor_en,
                    parts=parts,
                )
            )
        items = tuple(items_list)
        return IllustrationRegistryView(
            book_id=book_id,
            generation_id=target_generation.id,
            is_current=is_current,
            items=items,
            pagination=_make_pagination(offset=offset, limit=limit, total=total),
        )


__all__ = [
    "IllustrationAnchorView",
    "IllustrationAppearancePart",
    "IllustrationAppearanceView",
    "IllustrationChapterHeaderView",
    "IllustrationCostBucketView",
    "IllustrationCostsView",
    "IllustrationDefaultsHintView",
    "IllustrationHistoryItemView",
    "IllustrationMomentView",
    "IllustrationPaginationView",
    "IllustrationRegistryItemView",
    "IllustrationRegistryProgressView",
    "IllustrationRegistryView",
    "IllustrationSelectedChapterView",
    "IllustrationSettingsView",
    "IllustrationSourceProgressView",
    "IllustrationView",
    "IllustrationVisualPartSource",
    "build_illustration_registry_view",
    "build_illustration_view",
]
