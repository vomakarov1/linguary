"""Finite resumable tournament for selecting diverse chapter illustration moments (`ALG-03`)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid4

from linguary.application.context_builder import source_text_for_model, textual_blocks
from linguary.application.illustration_anchors import (
    occurrence_key,
    resolve_text_evidence,
    text_evidence_repair_reason,
)
from linguary.application.illustration_context import (
    IllustrationContext,
    _collect_book_glossary_terms_ru,
    compact_safe_detail,
    decode_wire_id_aliases,
    encode_wire_id_aliases,
    fit_glossary_terms_to_wire_budget,
    is_context_limit_error,
    is_incompatible_route_error,
    is_transient_error,
    is_truncated_error,
    normalize_name_token,
    pack_items_by_wire_budget,
    resolve_quote_anchor,
)
from linguary.application.illustration_dto import (
    IllustrationCandidateEventV2DTO,
    IllustrationCandidatesResponse,
    IllustrationCandidatesV2Response,
    IllustrationSelectionResponse,
)
from linguary.application.illustration_reference import (
    display_name_at_position as _display_name_at_position,
)
from linguary.application.illustration_source import (
    IllustrationSource,
    IllustrationSourceSnapshot,
    SectionManifestEntry,
)
from linguary.application.illustrations import (
    advance_section_after_scope_failure,
    dispatch_scope_task,
    finalize_generation_state_in_tx,
    revoke_active_in_transaction,
    skip_scopes_and_supersede_tasks,
    stop_unsupported_generation_in_tx,
)
from linguary.application.llm_rejections import finalize_response, record_rejection
from linguary.application.ports.illustrations import IllustrationRuntimePort
from linguary.application.ports.llm import (
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMResponseKind,
)
from linguary.application.ports.persistence import UnitOfWork
from linguary.application.prompts.illustrations import (
    _STAGE_INSTRUCTIONS,
    _V2_STAGE_INSTRUCTIONS,
)
from linguary.application.retry_policy import ResultValidationError, RetryPolicy
from linguary.domain import (
    DocumentBlock,
    DocumentSection,
    ErrorType,
    ProcessingTask,
    TaskError,
    TaskType,
    glossary_key,
)
from linguary.domain.book_conditions import thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustrations import (
    ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
    ILLUSTRATION_POLICY_VERSION,
    IllustrationAttemptState,
    IllustrationError,
    IllustrationGeneration,
    IllustrationGenerationState,
    IllustrationLimitError,
    IllustrationOwnershipError,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScope,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettingsRevision,
    format_position_key,
)
from linguary.domain.llm_log import LLMCallStage

_MAX_SHORTLIST = 24
_MAX_CANDIDATE_BLOCKS_PER_CHUNK = 128
_MAX_V2_CANDIDATE_SCENES_PER_BATCH = 8
_MAX_KNOWN_ENTITIES_PER_KIND = 40
_DEFAULT_ZERO_REASON_RU = "В этой главе не нашлось выразительных визуальных моментов для иллюстрации."


def _batch_max_candidates(scene_count: int, policy: IllustrationPolicy) -> int:
    if scene_count <= 1:
        return policy.max_candidates_per_scene
    return min(
        scene_count * policy.max_candidates_per_scene,
        max(policy.max_candidates_per_scene, _MAX_V2_CANDIDATE_SCENES_PER_BATCH),
    )


def _make_batch_scene_meta(section_id: str, batch_scenes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(batch_scenes) == 1:
        return dict(batch_scenes[0])
    first_ord, last_ord = int(batch_scenes[0]["scene_order"]), int(batch_scenes[-1]["scene_order"])
    return {
        "scene_id": f"{section_id}:scenes:{first_ord}-{last_ord}",
        "scene_order": first_ord,
        "scene_summary": " | ".join(
            s for sm in batch_scenes if (s := str(sm.get("scene_summary", "")).strip())
        ),
        "location": ", ".join(
            dict.fromkeys(loc for sm in batch_scenes if (loc := str(sm.get("location", "")).strip()))
        ),
        "participants": list(
            dict.fromkeys(str(p) for sm in batch_scenes for p in sm.get("participants", ()) if str(p).strip())
        ),
        "scene_start_block_id": str(batch_scenes[0]["scene_start_block_id"]),
        "scene_end_block_id": str(batch_scenes[-1]["scene_end_block_id"]),
        "scenes": [
            {
                "scene_summary": str(sm.get("scene_summary", "")),
                "location": str(sm.get("location", "")),
                "block_order_range": [int(sm["blocks"][0]["block_order"]), int(sm["blocks"][-1]["block_order"])],
            }
            for sm in batch_scenes
            if sm.get("blocks")
        ],
        "batch_scenes": [
            {
                "scene_id": str(sm["scene_id"]),
                "scene_order": int(sm["scene_order"]),
                "scene_summary": str(sm.get("scene_summary", "")),
                "location": str(sm.get("location", "")),
                "participants": list(sm.get("participants", ())),
                "scene_start_block_id": str(sm["scene_start_block_id"]),
                "scene_end_block_id": str(sm["scene_end_block_id"]),
                "block_ids": [str(b["block_id"]) for b in sm["blocks"]],
            }
            for sm in batch_scenes
        ],
    }


def _pack_candidate_scene_batches(
    scene_units: Sequence[dict[str, Any]],
    *,
    build_batch_request: Callable[[Sequence[dict[str, Any]]], LLMRequest[Any]],
    sizer: Any,
    target_bytes: int,
    max_scenes: int,
    max_blocks: int,
) -> tuple[tuple[dict[str, Any], ...], ...]:
    """Pack consecutive disjoint chapter scenes into bounded v2 CANDIDATES batches."""
    batches: list[tuple[dict[str, Any], ...]] = []
    cur: list[dict[str, Any]] = []
    cur_blocks = 0
    cur_bids: set[str] = set()
    for unit in scene_units:
        u_bids = {str(b["block_id"]) for b in unit.get("blocks", ())}
        u_blocks = len(unit.get("blocks", ()))
        if cur:
            if (
                len(cur) < max_scenes
                and cur_blocks + u_blocks <= max_blocks
                and cur_bids.isdisjoint(u_bids)
                and sizer.measure(build_batch_request([*cur, unit])).size_bytes <= target_bytes
            ):
                cur.append(unit)
                cur_blocks += u_blocks
                cur_bids.update(u_bids)
                continue
            batches.append(tuple(cur))
            cur, cur_blocks, cur_bids = [], 0, set()
        if max_scenes <= 1 or u_blocks >= max_blocks or sizer.measure(build_batch_request([unit])).size_bytes > target_bytes:
            batches.append((unit,))
        else:
            cur, cur_blocks, cur_bids = [unit], u_blocks, set(u_bids)
    if cur:
        batches.append(tuple(cur))
    return tuple(batches)


def _load_registry_entity_ids(
    tx: UnitOfWork,
    generation_id: str,
    kind: IllustrationRegistryKind,
) -> set[str]:
    entity_ids: set[str] = set()
    offset = 0
    while True:
        page, total = tx.illustrations.query_registry_items(
            generation_id,
            kind=kind,
            offset=offset,
            limit=200,
        )
        for item in page:
            if item.entity_id:
                entity_ids.add(item.entity_id)
        offset += len(page)
        if offset >= total or not page:
            break
    return entity_ids


def _load_entity_payloads(tx: UnitOfWork, generation_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    offset = 0
    while True:
        page, total = tx.illustrations.query_registry_items(
            generation_id,
            kind=IllustrationRegistryKind.ENTITY,
            offset=offset,
            limit=200,
        )
        for item in page:
            items.append(item.raw_payload())
        offset += len(page)
        if offset >= total or not page:
            break
    if not items:
        return items
    entity_ids_with_facts = _load_registry_entity_ids(
        tx, generation_id, IllustrationRegistryKind.FACT
    )
    entity_ids_with_design = _load_registry_entity_ids(
        tx, generation_id, IllustrationRegistryKind.DESIGN
    )
    for ent in items:
        eid = str(ent.get("entity_id") or "")
        ent["has_facts"] = eid in entity_ids_with_facts
        ent["has_design_card"] = eid in entity_ids_with_design
    return items


def _entity_has_facts(ent: Mapping[str, Any]) -> bool:
    if bool(ent.get("has_facts")):
        return True
    raw_fc = ent.get("fact_count")
    return type(raw_fc) is int and raw_fc > 0


def _entity_mention_count(ent: Mapping[str, Any]) -> int:
    raw = ent.get("mention_count")
    if type(raw) is int:
        return raw
    occs = ent.get("occurrences")
    return len(occs) if isinstance(occs, (list, tuple)) else 0


def _entity_is_rich(ent: Mapping[str, Any]) -> bool:
    if _entity_has_facts(ent) or bool(ent.get("has_design_card")):
        return True
    return bool(ent.get("forms")) and _entity_mention_count(ent) >= 2


def _entity_is_zero_fact_singleton(ent: Mapping[str, Any]) -> bool:
    if _entity_has_facts(ent) or bool(ent.get("has_design_card")):
        return False
    return _entity_mention_count(ent) <= 1


_MAX_KNOWN_ENTITY_ALIASES = 3


def _known_entities_context_for_chapter(
    tx: UnitOfWork,
    generation_id: str,
    *,
    section_order: int,
    max_position_key: str | None = None,
    preloaded_entities: Sequence[Mapping[str, Any]] | None = None,
    limit_per_kind: int = _MAX_KNOWN_ENTITIES_PER_KIND,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, list[str]]]:
    """Collect clean spoiler-free known names and separate non-spoiler aliases visible by `max_position_key`."""
    chapter_end_pos = format_position_key(section_order, 999_999, 99_999_999)
    effective_max_pos = max_position_key or chapter_end_pos
    entities = (
        list(preloaded_entities)
        if preloaded_entities is not None
        else _load_entity_payloads(tx, generation_id)
    )
    persons: list[tuple[int, str, str, str, list[str]]] = []
    locations: list[tuple[int, str, str, str, list[str]]] = []
    for ent in entities:
        raw_orders = ent.get("section_orders")
        has_orders = isinstance(raw_orders, (list, tuple))
        in_current = has_orders and any(
            type(o) is int and o == section_order for o in raw_orders
        )
        first_pos = str(ent.get("first_position_key") or "")
        if first_pos and first_pos > effective_max_pos:
            continue
        if not in_current:
            if not first_pos and has_orders and not any(
                type(o) is int and o <= section_order for o in raw_orders
            ):
                continue
        display_name = _display_name_at_position(ent, effective_max_pos).strip()
        if not display_name:
            continue
        display_norm = normalize_name_token(display_name)
        visible_aliases: list[str] = []
        raw_positions = ent.get("alias_first_positions")
        if isinstance(raw_positions, Mapping):
            eligible_aliases: list[tuple[str, str, str]] = []
            for raw_alias, pos in raw_positions.items():
                if (
                    raw_alias is None
                    or not isinstance(pos, str)
                    or not pos
                    or pos > effective_max_pos
                ):
                    continue
                clean_alias = str(raw_alias).strip()
                if not clean_alias:
                    continue
                alias_norm = normalize_name_token(clean_alias)
                if not alias_norm or alias_norm == display_norm:
                    continue
                eligible_aliases.append((pos, clean_alias.casefold(), clean_alias))
            eligible_aliases.sort()
            seen_alias_norms: set[str] = set()
            for _, _, clean_alias in eligible_aliases:
                alias_norm = normalize_name_token(clean_alias)
                if alias_norm in seen_alias_norms:
                    continue
                seen_alias_norms.add(alias_norm)
                visible_aliases.append(clean_alias)
                if len(visible_aliases) >= _MAX_KNOWN_ENTITY_ALIASES:
                    break
        priority = 0 if in_current else 1
        row = (priority, first_pos, display_name.casefold(), display_name, visible_aliases)
        kind = str(ent.get("entity_kind", ""))
        if kind == "person":
            persons.append(row)
        elif kind == "location":
            locations.append(row)

    known_entity_aliases: dict[str, list[str]] = {}

    def _finalize(rows: list[tuple[int, str, str, str, list[str]]]) -> tuple[str, ...]:
        rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
        seen: set[str] = set()
        out: list[str] = []
        for _, _, key, name, aliases_list in rows:
            if key in seen:
                continue
            seen.add(key)
            out.append(name)
            if aliases_list and name not in known_entity_aliases:
                known_entity_aliases[name] = aliases_list
            if len(out) >= limit_per_kind:
                break
        return tuple(out)

    known_chars = _finalize(persons)
    known_locs = _finalize(locations)
    return known_chars, known_locs, known_entity_aliases


def _known_entity_names_for_chapter(
    tx: UnitOfWork,
    generation_id: str,
    *,
    section_order: int,
    limit_per_kind: int = _MAX_KNOWN_ENTITIES_PER_KIND,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Collect spoiler-free known character and location names visible by the end of `section_order`."""
    known_chars, known_locs, _ = _known_entities_context_for_chapter(
        tx, generation_id, section_order=section_order, limit_per_kind=limit_per_kind
    )
    return known_chars, known_locs


def _default_id() -> str:
    return str(uuid4())


@dataclass(frozen=True, slots=True)
class SelectedAnchor:
    block_id: str
    start: int
    end: int
    quote: str
    position_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "start": self.start,
            "end": self.end,
            "quote": self.quote,
            "position_key": self.position_key,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SelectedAnchor:
        return cls(
            block_id=str(raw["block_id"]),
            start=int(raw["start"]),
            end=int(raw["end"]),
            quote=str(raw["quote"]),
            position_key=str(raw["position_key"]),
        )


@dataclass(frozen=True, slots=True)
class SelectedMomentCard:
    """Grounded chapter moment candidate or selected winner."""

    candidate_id: str
    section_id: str
    scene_id: str
    title_ru: str
    event_ru: str
    significance_ru: str
    reason_ru: str
    event_kind: str
    event_position_key: str
    anchors: tuple[SelectedAnchor, ...]
    insert_after_block_id: str | None
    participant_names: tuple[str, ...]
    location_names: tuple[str, ...]
    scene_start_block_id: str
    scene_end_block_id: str
    participant_occurrence_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "section_id": self.section_id,
            "scene_id": self.scene_id,
            "title_ru": self.title_ru,
            "event_ru": self.event_ru,
            "significance_ru": self.significance_ru,
            "reason_ru": self.reason_ru,
            "event_kind": self.event_kind,
            "event_position_key": self.event_position_key,
            "anchors": [a.to_dict() for a in self.anchors],
            "insert_after_block_id": self.insert_after_block_id,
            "participant_names": list(self.participant_names),
            "location_names": list(self.location_names),
            "scene_start_block_id": self.scene_start_block_id,
            "scene_end_block_id": self.scene_end_block_id,
            **({"participant_occurrence_keys": list(self.participant_occurrence_keys)}
               if self.participant_occurrence_keys else {}),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SelectedMomentCard:
        return cls(
            candidate_id=str(raw["candidate_id"]),
            section_id=str(raw["section_id"]),
            scene_id=str(raw["scene_id"]),
            title_ru=str(raw["title_ru"]),
            event_ru=str(raw["event_ru"]),
            significance_ru=str(raw["significance_ru"]),
            reason_ru=str(raw.get("reason_ru") or raw["significance_ru"]),
            event_kind=str(raw["event_kind"]),
            event_position_key=str(raw["event_position_key"]),
            anchors=tuple(SelectedAnchor.from_dict(a) for a in raw.get("anchors", ())),
            insert_after_block_id=(
                None
                if raw.get("insert_after_block_id") is None
                else str(raw["insert_after_block_id"])
            ),
            participant_names=tuple(str(n) for n in raw.get("participant_names", ())),
            location_names=tuple(str(n) for n in raw.get("location_names", ())),
            scene_start_block_id=str(raw.get("scene_start_block_id", "")),
            scene_end_block_id=str(raw.get("scene_end_block_id", "")),
            participant_occurrence_keys=tuple(raw.get("participant_occurrence_keys", ())),
        )


@dataclass(frozen=True, slots=True)
class SelectedMoments:
    """Finalized output of `ALG-03` for one chapter."""

    section_id: str
    winners: tuple[SelectedMomentCard, ...]
    shortlist: tuple[SelectedMomentCard, ...]
    zero_reason_ru: str | None


def _anchors_overlap(a: Sequence[SelectedAnchor], b: Sequence[SelectedAnchor]) -> bool:
    for aa in a:
        for bb in b:
            if aa.block_id != bb.block_id:
                continue
            if aa.start < bb.end and bb.start < aa.end:
                return True
    return False


def effective_chapter_illustration_cap(
    max_per_chapter: int,
    content_block_count: int,
    scene_count: int,
) -> int:
    """Scale chapter illustration cap smoothly by chapter length and scene count."""
    if content_block_count <= 2 and scene_count <= 1:
        return min(max_per_chapter, 1)
    if content_block_count <= 8 and scene_count <= 2:
        return min(max_per_chapter, 2)
    if content_block_count <= 25 or scene_count <= 3:
        return min(max_per_chapter, 3)
    if content_block_count <= 55 or scene_count <= 5:
        return min(max_per_chapter, 4)
    return max_per_chapter


def effective_min_block_gap(block_count: int, target_cap: int) -> int:
    """Compute minimum block distance between chosen moments in one chapter."""
    if block_count < 12:
        return 0
    return min(8, max(2, block_count // max(target_cap * 4, 1)))


def _moment_block_position(
    card: SelectedMomentCard, block_order_by_id: Mapping[str, int]
) -> int | None:
    if card.insert_after_block_id and card.insert_after_block_id in block_order_by_id:
        return block_order_by_id[card.insert_after_block_id]
    for anchor in card.anchors:
        if anchor.block_id in block_order_by_id:
            return block_order_by_id[anchor.block_id]
    return None


def moments_conflict_diversity(
    a: SelectedMomentCard,
    b: SelectedMomentCard,
    *,
    block_order_by_id: Mapping[str, int] | None = None,
    min_block_gap: int = 0,
) -> bool:
    """Return `True` iff two moments represent a duplicate or too-close beat within the same chapter.

    - Overlapping quote anchors on the same block always conflict.
    - Identical normalized `title_ru` or `event_ru` always conflict.
    - Same `scene_id` + same normalized `event_kind` conflict (same beat type in same scene).
    - Distinct scenes with distinct conflicts sharing a broad `event_kind` (e.g. two different
      `'action'` conflicts in different scenes) do NOT conflict unless `min_block_gap > 0`
      and their resolved block positions are closer than `min_block_gap`.
    """
    if a.candidate_id == b.candidate_id:
        return True
    if _anchors_overlap(a.anchors, b.anchors):
        return True
    if normalize_name_token(a.title_ru) and normalize_name_token(a.title_ru) == normalize_name_token(
        b.title_ru
    ):
        return True
    if normalize_name_token(a.event_ru) and normalize_name_token(a.event_ru) == normalize_name_token(
        b.event_ru
    ):
        return True
    if (
        a.scene_id == b.scene_id
        and normalize_name_token(a.event_kind)
        and normalize_name_token(a.event_kind) == normalize_name_token(b.event_kind)
    ):
        return True
    if min_block_gap > 0 and block_order_by_id is not None:
        pos_a = _moment_block_position(a, block_order_by_id)
        pos_b = _moment_block_position(b, block_order_by_id)
        if pos_a is not None and pos_b is not None and abs(pos_a - pos_b) < min_block_gap:
            return True
    return False


def enforce_intra_chapter_diversity(
    winners: Sequence[SelectedMomentCard],
    shortlist: Sequence[SelectedMomentCard],
    *,
    zero_reason_ru: str | None = None,
    block_order_by_id: Mapping[str, int] | None = None,
    min_block_gap: int | None = None,
) -> tuple[tuple[SelectedMomentCard, ...], tuple[SelectedMomentCard, ...], str | None]:
    """Validate pairwise diversity among a chapter's winners, replacing duplicates from LIFO shortlist.

    - Promoted runner-ups use their grounded `significance_ru` as `reason_ru`.
    - At most `len(shortlist)` replacement attempts are performed.
    - Final winners and rejected duplicate beats are stripped from the returned `shortlist`.
    """
    if min_block_gap is None:
        effective_gap = (
            effective_min_block_gap(len(block_order_by_id), max(len(winners), 1))
            if block_order_by_id is not None
            else 0
        )
    else:
        effective_gap = min_block_gap if block_order_by_id is not None else 0

    accepted: list[SelectedMomentCard] = []
    rejected_ids: set[str] = set()
    available_shortlist = list(shortlist)

    for candidate in winners:
        if not any(
            moments_conflict_diversity(
                candidate,
                existing,
                block_order_by_id=block_order_by_id,
                min_block_gap=effective_gap,
            )
            for existing in accepted
        ):
            accepted.append(candidate)
            continue

        # Duplicate beat -> reject and try replacing strictly from LIFO shortlist.
        rejected_ids.add(candidate.candidate_id)
        replacement: SelectedMomentCard | None = None
        for idx, runner_up in enumerate(available_shortlist):
            if runner_up.candidate_id in rejected_ids or any(
                runner_up.candidate_id == w.candidate_id for w in accepted
            ):
                continue
            if not any(
                moments_conflict_diversity(
                    runner_up,
                    existing,
                    block_order_by_id=block_order_by_id,
                    min_block_gap=effective_gap,
                )
                for existing in accepted
            ):
                replacement = replace(runner_up, reason_ru=runner_up.significance_ru)
                available_shortlist.pop(idx)
                break
        if replacement is not None:
            accepted.append(replacement)

    accepted.sort(key=lambda m: (m.event_position_key, m.candidate_id))
    winner_ids = {m.candidate_id for m in accepted}
    cleaned_shortlist: list[SelectedMomentCard] = []
    seen_shortlist: set[str] = set()
    for item in available_shortlist:
        if item.candidate_id in winner_ids or item.candidate_id in rejected_ids:
            continue
        if item.candidate_id in seen_shortlist:
            continue
        seen_shortlist.add(item.candidate_id)
        cleaned_shortlist.append(item)

    final_zero_reason = zero_reason_ru
    if not accepted:
        final_zero_reason = (zero_reason_ru or "").strip() or _DEFAULT_ZERO_REASON_RU
    else:
        final_zero_reason = None
    return tuple(accepted), tuple(cleaned_shortlist[:_MAX_SHORTLIST]), final_zero_reason


def deduplicate_candidates(
    cards: Sequence[SelectedMomentCard],
) -> tuple[tuple[SelectedMomentCard, ...], tuple[tuple[str, str], ...]]:
    """Deduplicate extracted candidates by `(scene_id, normalized evidence)` keeping earliest."""
    ordered = sorted(cards, key=lambda c: (c.event_position_key, c.candidate_id))
    kept: list[SelectedMomentCard] = []
    rejected: list[tuple[str, str]] = []
    for card in ordered:
        duplicate_of: SelectedMomentCard | None = None
        for prev in kept:
            if prev.scene_id != card.scene_id:
                continue
            same_title = normalize_name_token(prev.title_ru) == normalize_name_token(card.title_ru)
            same_event = normalize_name_token(prev.event_ru) == normalize_name_token(card.event_ru)
            overlap_same_kind = _anchors_overlap(prev.anchors, card.anchors) and (
                normalize_name_token(prev.event_kind) == normalize_name_token(card.event_kind)
            )
            if same_title or same_event or overlap_same_kind:
                duplicate_of = prev
                break
        if duplicate_of is not None:
            rejected.append((card.candidate_id, f"дубликат события {duplicate_of.candidate_id}"))
            continue
        kept.append(card)
    return tuple(kept), tuple(rejected)


def _scene_candidate_units(
    entry: SectionManifestEntry,
    section: DocumentSection,
) -> list[dict[str, Any]]:
    """Build ordered per-scene source units for `ILLUSTRATION_CANDIDATES`."""
    blocks = textual_blocks(section)
    if not blocks:
        return []
    block_order_by_id = {b.id: idx for idx, b in enumerate(blocks)}
    units: list[dict[str, Any]] = []
    if entry.scenes:
        for s_idx, scene in enumerate(entry.scenes):
            s_start = block_order_by_id.get(scene.start_block_id, 0)
            s_end = block_order_by_id.get(scene.end_block_id, len(blocks) - 1)
            if s_end < s_start:
                s_start, s_end = s_end, s_start
            scene_blocks = blocks[s_start : s_end + 1]
            if not scene_blocks:
                continue
            units.append(
                {
                    "scene_id": scene.id or f"{entry.section_id}:scene:{s_idx}",
                    "scene_order": s_idx,
                    "scene_summary": scene.summary,
                    "location": scene.location,
                    "participants": list(scene.participants),
                    "scene_start_block_id": scene_blocks[0].id,
                    "scene_end_block_id": scene_blocks[-1].id,
                    "blocks": [
                        {
                            "source_unit_id": b.id,
                            "block_id": b.id,
                            "block_order": block_order_by_id[b.id],
                            "text": source_text_for_model(b),
                        }
                        for b in scene_blocks
                    ],
                }
            )
    if not units:
        synthetic_scene_id = f"{entry.section_id}:scene:0"
        units.append(
            {
                "scene_id": synthetic_scene_id,
                "scene_order": 0,
                "scene_summary": entry.title,
                "location": "",
                "participants": [],
                "scene_start_block_id": blocks[0].id,
                "scene_end_block_id": blocks[-1].id,
                "blocks": [
                    {
                        "source_unit_id": b.id,
                        "block_id": b.id,
                        "block_order": idx,
                        "text": source_text_for_model(b),
                    }
                    for idx, b in enumerate(blocks)
                ],
            }
        )
    return units


def _compact_card_for_selection(card: SelectedMomentCard) -> dict[str, Any]:
    return {
        "candidate_id": card.candidate_id,
        "scene_id": card.scene_id,
        "title_ru": card.title_ru,
        "event_ru": card.event_ru,
        "significance_ru": card.significance_ru,
        "event_kind": card.event_kind,
        "event_position_key": card.event_position_key,
        "participant_names": list(card.participant_names),
        "location_names": list(card.location_names),
    }


def _build_candidate_scope_spec(
    *,
    section_id: str,
    section_order: int,
    section_title: str,
    scope_key: str,
    scene_meta: Mapping[str, Any],
    blocks_chunk: Sequence[Mapping[str, Any]],
    depth: int,
    revision: IllustrationSettingsRevision,
    route_id: str,
    max_candidates: int | None = None,
    known_characters: Sequence[str] = (),
    known_locations: Sequence[str] = (),
    known_entity_aliases: Mapping[str, Sequence[str]] | None = None,
    glossary_terms_ru: Mapping[str, str] | None = None,
    registry_sha256: str | None = None,
    reusable: IllustrationScope | None = None,
) -> IllustrationScopeSpec:
    policy = revision.settings.policy
    eff_max_candidates = policy.max_candidates_per_scene if max_candidates is None else max_candidates
    expected_unit_ids = [str(b["source_unit_id"]) for b in blocks_chunk]
    ordered_block_ids = [str(b["block_id"]) for b in blocks_chunk]
    request_input: dict[str, Any] = {
        "section_id": section_id,
        "section_title": section_title,
        "scene_id": str(scene_meta["scene_id"]),
        "scene_summary": str(scene_meta.get("scene_summary", "")),
        "location": str(scene_meta.get("location", "")),
        "participants": list(scene_meta.get("participants", ())),
        "known_characters": list(known_characters),
        "known_locations": list(known_locations),
        "max_candidates": eff_max_candidates,
        "blocks": [thaw(b) for b in blocks_chunk],
    }
    if isinstance(scene_meta.get("scenes"), Sequence) and scene_meta["scenes"]:
        request_input["scenes"] = [thaw(s) for s in scene_meta["scenes"]]
    if known_entity_aliases:
        cleaned_aliases = {
            str(k): [str(a) for a in v if a is not None and str(a).strip()]
            for k, v in known_entity_aliases.items()
            if k is not None and str(k).strip() and v
        }
        cleaned_aliases = {k: v for k, v in cleaned_aliases.items() if v}
        if cleaned_aliases:
            request_input["known_entity_aliases"] = cleaned_aliases
    if glossary_terms_ru:
        cleaned_gloss = {
            str(k): str(v)
            for k, v in glossary_terms_ru.items()
            if k is not None and str(k).strip() and v is not None and str(v).strip()
        }
        if cleaned_gloss:
            request_input["glossary_terms_ru"] = cleaned_gloss
    anchored = policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
    instructions_sha256 = canonical_sha(
        _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.CANDIDATES]
        if anchored
        else _STAGE_INSTRUCTIONS[IllustrationScopeStage.CANDIDATES]
    )
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.CANDIDATES.value,
            "request_input": request_input,
            "model_prompts": revision.settings.model_for_stage(IllustrationScopeStage.CANDIDATES),
            "route_id": route_id,
            "style": revision.settings.style,
            "policy": policy.to_payload(),
            "instructions_sha256": instructions_sha256,
            **({"registry_sha256": registry_sha256} if registry_sha256 is not None else {}),
        }
    )
    raw_batch = scene_meta.get("batch_scenes")
    batch_scenes = [thaw(bs) for bs in raw_batch] if isinstance(raw_batch, Sequence) and len(raw_batch) > 1 else None
    summary = {
        "depth": depth,
        "is_composite": len(blocks_chunk) > 1 or bool(batch_scenes),
        "scene_id": str(scene_meta["scene_id"]),
        "instructions_sha256": instructions_sha256,
        **({"batch_scenes": batch_scenes} if batch_scenes is not None else {}),
        **({"registry_sha256": registry_sha256} if registry_sha256 is not None else {}),
        "scene_start_block_id": str(scene_meta["scene_start_block_id"]),
        "scene_end_block_id": str(scene_meta["scene_end_block_id"]),
        "expected_source_unit_ids": expected_unit_ids,
        "ordered_block_ids": ordered_block_ids,
        "max_candidates": eff_max_candidates,
        "request_input": request_input,
    }
    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
        return IllustrationScopeSpec(
            stage=IllustrationScopeStage.CANDIDATES,
            scope_key=scope_key,
            input_sha256=input_sha256,
            section_id=section_id,
            section_order=section_order,
            section_title=section_title,
            summary={**summary, "reused_from_scope_id": reusable.id},
            state=IllustrationScopeState.ACCEPTED,
            payload=reusable.payload,
            output_sha256=reusable.output_sha256,
        )
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.CANDIDATES,
        scope_key=scope_key,
        input_sha256=input_sha256,
        section_id=section_id,
        section_order=section_order,
        section_title=section_title,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


def _is_final_selection_scope(scope: IllustrationScope, section_id: str) -> bool:
    return (
        scope.scope_key == f"select:{section_id}:final"
        or scope.summary.get("kind") == "final_selection"
    )


def _selection_key_prefix(section_id: str, selection_pass: int) -> str:
    return f"select:{section_id}" if selection_pass <= 0 else f"select:{section_id}:p{selection_pass}"


def _build_selection_scope_spec(
    *,
    section_id: str,
    section_order: int,
    section_title: str,
    scope_key: str,
    round_num: int,
    group_idx: int,
    cards: Sequence[SelectedMomentCard],
    group_cap: int,
    depth: int,
    revision: IllustrationSettingsRevision,
    route_id: str,
    chapter_cap: int | None = None,
    carried_singletons: Sequence[SelectedMomentCard] = (),
    prior_shortlist: Sequence[SelectedMomentCard] = (),
    prior_zero_reasons: Sequence[str] = (),
    glossary_terms_ru: Mapping[str, str] | None = None,
    cand_set_sha: str | None = None,
    selection_pass: int = 0,
    reusable: IllustrationScope | None = None,
) -> IllustrationScopeSpec:
    policy = revision.settings.policy
    effective_cap = (
        revision.settings.max_per_chapter if chapter_cap is None else chapter_cap
    )
    request_input: dict[str, Any] = {
        "section_id": section_id,
        "section_title": section_title,
        "round": round_num,
        "group_cap": group_cap,
        "candidates": [_compact_card_for_selection(c) for c in cards],
    }
    if glossary_terms_ru:
        cleaned_gloss = {
            str(k): str(v)
            for k, v in glossary_terms_ru.items()
            if k is not None and str(k).strip() and v is not None and str(v).strip()
        }
        if cleaned_gloss:
            request_input["glossary_terms_ru"] = cleaned_gloss
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.SELECTION.value,
            "request_input": request_input,
            "model_prompts": revision.settings.model_for_stage(IllustrationScopeStage.SELECTION),
            "route_id": route_id,
            "style": revision.settings.style,
            "max_per_chapter": revision.settings.max_per_chapter,
            "effective_max_per_chapter": effective_cap,
            "policy": policy.to_payload(),
        }
    )
    ordered_block_ids = tuple(
        dict.fromkeys(a.block_id for c in cards for a in c.anchors)
    )
    summary = {
        "depth": depth,
        "is_composite": len(cards) > 2,
        "kind": "tournament_group",
        "round": round_num,
        "group_idx": group_idx,
        "group_cap": group_cap,
        "effective_max_per_chapter": effective_cap,
        **({"cand_set_sha": cand_set_sha} if cand_set_sha is not None else {}),
        **({"selection_pass": selection_pass} if selection_pass > 0 else {}),
        "expected_candidate_ids": [c.candidate_id for c in cards],
        "cards": [c.to_dict() for c in cards],
        "carried_singletons": [c.to_dict() for c in carried_singletons],
        "prior_shortlist": [c.to_dict() for c in prior_shortlist],
        "prior_zero_reasons": list(prior_zero_reasons),
        "ordered_block_ids": list(ordered_block_ids),
        "request_input": request_input,
    }
    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
        return IllustrationScopeSpec(
            stage=IllustrationScopeStage.SELECTION,
            scope_key=scope_key,
            input_sha256=input_sha256,
            section_id=section_id,
            section_order=section_order,
            section_title=section_title,
            summary={**summary, "reused_from_scope_id": reusable.id},
            state=IllustrationScopeState.ACCEPTED,
            payload=reusable.payload,
            output_sha256=reusable.output_sha256,
        )
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.SELECTION,
        scope_key=scope_key,
        input_sha256=input_sha256,
        section_id=section_id,
        section_order=section_order,
        section_title=section_title,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


@dataclass(frozen=True, slots=True)
class _ValidationOutcome:
    ok: bool
    payload: Mapping[str, Any] | None = None
    reason_code: str = IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    repair_reason: str = ""
    request_split: bool = False
    split_eligible: bool = False


class IllustrationSelection:
    """Plans and executes candidate extraction and finite tournament selection (`ALG-03`)."""

    def __init__(
        self,
        unit_of_work: UnitOfWork,
        *,
        source: IllustrationSource,
        runtime: IllustrationRuntimePort,
        id_factory: Callable[[], str] | None = None,
        notify_work_available: Callable[[], None] | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
        on_selection_ready: Callable[[UnitOfWork, IllustrationGeneration, IllustrationSettingsRevision, IllustrationSourceSnapshot, str], bool] | None = None,
    ) -> None:
        self._uow = unit_of_work
        self._source = source
        self._runtime = runtime
        self._id_factory = id_factory or _default_id
        self._notify_work_available = notify_work_available
        self._retry_policy = retry_policy or RetryPolicy(max_attempts=3)
        self._sleep = sleep_fn or asyncio.sleep
        self._on_selection_ready = on_selection_ready

    def plan_scopes(
        self,
        generation_id: str,
        section_id: str,
    ) -> tuple[IllustrationScope, ...]:
        """Plan bounded candidate scopes for one chapter in its own transaction."""
        dispatched = False
        with self._uow.transaction() as tx:
            gen = self._find_generation(tx, generation_id)
            if gen is None:
                return ()
            revision = tx.illustrations.get_settings(gen.book_id, gen.settings_id)
            if revision is None or not revision.settings.enabled:
                return ()
            snapshot = self._source.snapshot(tx, gen.book_id)
            if not snapshot.ready:
                return ()
            scopes, dispatched = self.plan_scopes_in_tx(
                tx,
                gen,
                revision,
                snapshot,
                section_id,
                id_factory=self._id_factory,
            )
        if dispatched and self._notify_work_available is not None:
            self._notify_work_available()
        return scopes

    def plan_scopes_in_tx(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot,
        section_id: str,
        *,
        id_factory: Callable[[], str] | None = None,
    ) -> tuple[tuple[IllustrationScope, ...], bool]:
        """Plan bounded `CANDIDATES` scopes (or advance tournament) inside an open transaction."""
        policy_version = (
            revision.settings.policy.policy_version
            if revision.id == generation.settings_id
            else None
        )
        if stop_unsupported_generation_in_tx(tx, generation, policy_version=policy_version):
            return (), False
        factory = id_factory or self._id_factory
        existing = tx.illustrations.list_scopes(
            generation.id, stage=IllustrationScopeStage.CANDIDATES, section_id=section_id
        )
        if existing:
            advanced = self._advance_section(
                tx, generation, revision, snapshot, section_id, id_factory=factory
            )
            return existing, advanced

        entry = next((e for e in snapshot.entries if e.section_id == section_id), None)
        if entry is None or entry.skipped:
            return (), False
        document = tx.documents.get(generation.book_id)
        if document is None:
            return (), False
        section = next((s for s in document.ordered_sections if s.id == section_id), None)
        if section is None:
            return (), False

        scene_units = _scene_candidate_units(entry, section)
        if not scene_units:
            self._persist_final_selection(
                tx,
                generation,
                revision,
                entry,
                SelectedMoments(
                    section_id=section_id,
                    winners=(),
                    shortlist=(),
                    zero_reason_ru=_DEFAULT_ZERO_REASON_RU,
                ),
            )
            return (), False

        policy = revision.settings.policy
        registry_sha256 = (
            generation.registry_sha256 if policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY else None
        )
        sizer = self._runtime.sizer_for(
            revision,
            LLMCallStage.ILLUSTRATION_CHAPTER,
            scope_stage=IllustrationScopeStage.CANDIDATES,
        )
        route_id = self._runtime.route_id()
        preloaded_entities = _load_entity_payloads(tx, generation.id)
        known_characters, known_locations, known_entity_aliases = (
            _known_entities_context_for_chapter(
                tx,
                generation.id,
                section_order=entry.order,
                preloaded_entities=preloaded_entities,
            )
        )
        priority_glossary_keys: set[str] = set()
        for scene_meta in scene_units:
            for part in scene_meta.get("participants", ()):
                if part and str(part).strip():
                    k = glossary_key(str(part))
                    if k:
                        priority_glossary_keys.add(k)
            loc = scene_meta.get("location")
            if loc and str(loc).strip():
                k = glossary_key(str(loc))
                if k:
                    priority_glossary_keys.add(k)
        for name in (*known_characters, *known_locations):
            k = glossary_key(name)
            if k:
                priority_glossary_keys.add(k)
        chapter_glossary_terms_ru = _collect_book_glossary_terms_ru(
            tx,
            generation.book_id,
            generation_id=generation.id,
            max_section_order=entry.order,
            priority_keys=frozenset(priority_glossary_keys),
        )

        specs: list[IllustrationScopeSpec] = []
        anchored = policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY

        def _make_cand_req(
            chunk: Sequence[dict[str, Any]],
            cur_glossary: Mapping[str, str],
            meta: Mapping[str, Any],
            *,
            req_max: int = policy.max_candidates_per_scene,
            kc: Sequence[str] = known_characters,
            kl: Sequence[str] = known_locations,
            ka: Mapping[str, Sequence[str]] = known_entity_aliases,
        ) -> LLMRequest[Any]:
            payload: dict[str, Any] = {
                "section_id": section_id,
                "section_title": entry.title,
                "scene_id": str(meta["scene_id"]),
                "scene_summary": str(meta.get("scene_summary", "")),
                "location": str(meta.get("location", "")),
                "participants": list(meta.get("participants", ())),
                "known_characters": list(kc),
                "known_locations": list(kl),
                "max_candidates": req_max,
                "blocks": list(chunk),
            }
            if meta.get("scenes"):
                payload["scenes"] = [thaw(s) for s in meta["scenes"]]
            if ka:
                payload["known_entity_aliases"] = {k: list(v) for k, v in ka.items()}
            if cur_glossary:
                payload["glossary_terms_ru"] = dict(cur_glossary)
            return IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_CANDIDATES,
                stage=IllustrationScopeStage.CANDIDATES,
                input_payload=payload,
                book_id=snapshot.book_id,
                conditions_id=snapshot.conditions_id,
                policy=policy,
            )

        if anchored and len(scene_units) > 1:
            all_blocks = [b for sm in scene_units for b in sm["blocks"]]
            heaviest_all = (
                max(all_blocks, key=lambda b: len(str(b.get("text", "")).encode("utf-8")))
                if all_blocks
                else None
            )
            base_glossary = (
                fit_glossary_terms_to_wire_budget(
                    chapter_glossary_terms_ru,
                    build_request=lambda g, _hb=heaviest_all: _make_cand_req([_hb], g, scene_units[0]),
                    sizer=sizer,
                    target_bytes=policy.initial_target_bytes,
                )
                if chapter_glossary_terms_ru and heaviest_all is not None
                else {}
            )
            scene_batches = _pack_candidate_scene_batches(
                scene_units,
                build_batch_request=lambda bs: _make_cand_req(
                    [b for sm in bs for b in sm["blocks"]],
                    base_glossary,
                    _make_batch_scene_meta(section_id, bs),
                    req_max=_batch_max_candidates(len(bs), policy),
                ),
                sizer=sizer,
                target_bytes=policy.initial_target_bytes,
                max_scenes=_MAX_V2_CANDIDATE_SCENES_PER_BATCH,
                max_blocks=_MAX_CANDIDATE_BLOCKS_PER_CHUNK,
            )
        else:
            scene_batches = tuple((sm,) for sm in scene_units)

        for b_idx, batch_scenes in enumerate(scene_batches):
            if len(batch_scenes) > 1:
                batch_meta = _make_batch_scene_meta(section_id, batch_scenes)
                combined = [b for sm in batch_scenes for b in sm["blocks"]]
                eff_max = _batch_max_candidates(len(batch_scenes), policy)
                planned_chunks: list[tuple[str, Mapping[str, Any], Sequence[dict[str, Any]], int, Mapping[str, str]]] = [
                    (f"cand:{section_id}:b{b_idx:03d}", batch_meta, combined, eff_max, chapter_glossary_terms_ru)
                ]
            else:
                sm = batch_scenes[0]
                s_idx, blocks_list = int(sm["scene_order"]), sm["blocks"]
                heaviest_scene_blk = (
                    max(blocks_list, key=lambda b: len(str(b.get("text", "")).encode("utf-8")))
                    if blocks_list
                    else None
                )
                bounded_gloss = (
                    fit_glossary_terms_to_wire_budget(
                        chapter_glossary_terms_ru,
                        build_request=lambda g, _hb=heaviest_scene_blk, _sm=sm: _make_cand_req(
                            [_hb], g, _sm
                        ),
                        sizer=sizer,
                        target_bytes=policy.initial_target_bytes,
                    )
                    if chapter_glossary_terms_ru and heaviest_scene_blk is not None
                    else {}
                )
                chunks = pack_items_by_wire_budget(
                    blocks_list,
                    build_request=lambda ch, _g=bounded_gloss, _sm=sm: _make_cand_req(ch, _g, _sm),
                    sizer=sizer,
                    target_bytes=policy.initial_target_bytes,
                    max_items=_MAX_CANDIDATE_BLOCKS_PER_CHUNK,
                )
                planned_chunks = [
                    (f"cand:{section_id}:s{s_idx:03d}:p{c_idx:03d}", sm, chunk, policy.max_candidates_per_scene, bounded_gloss)
                    for c_idx, chunk in enumerate(chunks)
                ]

            for scope_key, meta, chunk, eff_max, raw_gloss in planned_chunks:
                orders = [int(b["block_order"]) for b in chunk if b.get("block_order") is not None]
                end_pos = format_position_key(entry.order, max(orders), 99_999_999) if orders else None
                kc, kl, ka = _known_entities_context_for_chapter(
                    tx, generation.id, section_order=entry.order, max_position_key=end_pos, preloaded_entities=preloaded_entities
                )
                gloss = (
                    fit_glossary_terms_to_wire_budget(
                        raw_gloss,
                        build_request=lambda g, _c=chunk, _m=meta, _e=eff_max, _kc=kc, _kl=kl, _ka=ka: _make_cand_req(
                            _c, g, _m, req_max=_e, kc=_kc, kl=_kl, ka=_ka
                        ),
                        sizer=sizer,
                        target_bytes=policy.initial_target_bytes,
                    )
                    if len(batch_scenes) > 1 and raw_gloss
                    else raw_gloss
                )
                draft = _build_candidate_scope_spec(
                    section_id=section_id, section_order=entry.order, section_title=entry.title,
                    scope_key=scope_key, scene_meta=meta, blocks_chunk=chunk, depth=0,
                    revision=revision, route_id=route_id, max_candidates=eff_max,
                    known_characters=kc, known_locations=kl, known_entity_aliases=ka,
                    glossary_terms_ru=gloss, registry_sha256=registry_sha256,
                )
                reusable = tx.illustrations.find_reusable_scope(
                    generation.book_id, stage=IllustrationScopeStage.CANDIDATES, input_sha256=draft.input_sha256
                )
                if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
                    draft = replace(
                        draft, state=IllustrationScopeState.ACCEPTED, payload=reusable.payload,
                        output_sha256=reusable.output_sha256,
                        summary={**draft.summary, "reused_from_scope_id": reusable.id},
                    )
                specs.append(draft)

        scopes = tx.illustrations.upsert_scopes(generation.id, specs)
        dispatched = False
        for scope in scopes:
            if scope.state is IllustrationScopeState.PENDING:
                dispatch_scope_task(
                    tx,
                    scope,
                    generation_id=generation.id,
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    id_factory=factory,
                    book_id=generation.book_id,
                )
                dispatched = True
        if not dispatched:
            if self._advance_section(
                tx, generation, revision, snapshot, section_id, id_factory=factory
            ):
                dispatched = True
        return scopes, dispatched

    def selected_moments(
        self,
        generation_id: str,
        section_id: str,
    ) -> SelectedMoments:
        """Read finalized `SelectedMoments` for a chapter (winners, LIFO shortlist, zero_reason)."""
        with self._uow.transaction() as tx:
            return self.selected_moments_in_tx(tx, generation_id, section_id)

    def selected_moments_in_tx(
        self,
        tx: UnitOfWork,
        generation_id: str,
        section_id: str,
    ) -> SelectedMoments:
        scopes = tx.illustrations.list_scopes(
            generation_id, stage=IllustrationScopeStage.SELECTION, section_id=section_id
        )
        final_scope = next(
            (
                s
                for s in scopes
                if s.state is IllustrationScopeState.ACCEPTED
                and _is_final_selection_scope(s, section_id)
            ),
            None,
        )
        if final_scope is None or final_scope.payload is None:
            raise IllustrationError(
                IllustrationReasonCode.GENERATION_CONFLICT,
                f"отбор моментов для главы {section_id} ещё не завершён",
            )
        payload = final_scope.payload
        winners = tuple(SelectedMomentCard.from_dict(w) for w in payload.get("winners", ()))
        shortlist = tuple(SelectedMomentCard.from_dict(s) for s in payload.get("shortlist", ()))
        zero_reason = payload.get("zero_reason_ru")
        return SelectedMoments(
            section_id=section_id,
            winners=winners,
            shortlist=shortlist,
            zero_reason_ru=str(zero_reason) if zero_reason is not None else None,
        )

    async def run_task(self, task: ProcessingTask) -> None:
        """Execute one `CANDIDATES` or `SELECTION` scope using 3-tx `ALG-04`."""
        scope_id = task.scope_id
        if not scope_id:
            return
        book_id = task.book_id
        generation_id = task.operation_id.split(":", 1)[0]

        repair_summary: str | None = None
        repairs_used = 0
        activation_calls_used = 0
        first_call = True
        entities: list[dict[str, Any]] = []
        notify_after = False

        while True:
            with self._uow.transaction() as tx:
                scope = tx.illustrations.get_scope(scope_id)
                if scope is None or scope.generation_id != generation_id:
                    return
                if scope.stage not in {
                    IllustrationScopeStage.CANDIDATES,
                    IllustrationScopeStage.SELECTION,
                }:
                    return
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                if (
                    gen is None
                    or head.active_generation_id != gen.id
                    or gen.state is IllustrationGenerationState.REVOKED
                ):
                    if not first_call:
                        self._abort_stale_running_scope(
                            tx,
                            scope,
                            task_id=task.id,
                            book_id=book_id,
                            generation_id=generation_id,
                            reason_code=IllustrationReasonCode.STALE_ATTEMPT.value,
                        )
                    return
                revision = tx.illustrations.get_settings(book_id, gen.settings_id)
                if stop_unsupported_generation_in_tx(
                    tx,
                    gen,
                    policy_version=(
                        revision.settings.policy.policy_version if revision is not None else None
                    ),
                ):
                    return
                if (
                    revision is None
                    or head.settings_id != revision.id
                    or not revision.settings.enabled
                ):
                    if not first_call:
                        stale_code = (
                            IllustrationReasonCode.CHANNEL_DISABLED.value
                            if revision is not None and not revision.settings.enabled
                            else IllustrationReasonCode.SETTINGS_CHANGED.value
                        )
                        self._abort_stale_running_scope(
                            tx,
                            scope,
                            task_id=task.id,
                            book_id=book_id,
                            generation_id=generation_id,
                            reason_code=stale_code,
                        )
                    return

                snapshot = self._source.snapshot(tx, book_id)
                if (
                    not snapshot.compatible
                    or (snapshot.source_sha256 is not None and snapshot.source_sha256 != gen.source_sha256)
                    or (
                        gen.manifest_sha256 is not None
                        and snapshot.manifest_sha256 != gen.manifest_sha256
                    )
                ):
                    revoke_active_in_transaction(
                        tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                    )
                    self._supersede_task(tx, task.id)
                    return

                section_id = scope.section_id
                if section_id is None:
                    return

                if first_call:
                    ch_scopes = tx.illustrations.list_scopes(
                        gen.id, stage=IllustrationScopeStage.CHAPTER, section_id=section_id
                    )
                    if (
                        scope.state is IllustrationScopeState.SKIPPED
                        or any(s.state is IllustrationScopeState.ACCEPTED for s in ch_scopes)
                    ):
                        if scope.state is IllustrationScopeState.PENDING:
                            skip_scopes_and_supersede_tasks(tx, book_id, [scope])
                        self._supersede_task(tx, task.id)
                        finalize_generation_state_in_tx(tx, book_id, gen.id)
                        return

                if first_call and scope.state is IllustrationScopeState.PENDING:
                    reusable = tx.illustrations.find_reusable_scope(
                        book_id, stage=scope.stage, input_sha256=scope.input_sha256
                    )
                    if (
                        reusable is not None
                        and reusable.payload is not None
                        and reusable.output_sha256 is not None
                    ):
                        tx.illustrations.accept_scope(
                            scope.id,
                            attempt_id=None,
                            expected_input_sha256=scope.input_sha256,
                            payload=reusable.payload,
                            output_sha256=reusable.output_sha256,
                            summary={**thaw(scope.summary), "reused_from_scope_id": reusable.id},
                        )
                        if self._advance_section(
                            tx, gen, revision, snapshot, section_id, id_factory=self._id_factory
                        ):
                            notify_after = True
                        else:
                            finalize_generation_state_in_tx(tx, book_id, gen.id)
                        self._mark_task_succeeded(tx, task.id)
                        break

                policy = revision.settings.policy
                try:
                    if first_call:
                        attempt = tx.illustrations.claim_scope(
                            scope.id,
                            task_id=task.id,
                            expected_generation_id=gen.id,
                            max_calls=policy.max_calls_per_scope_activation,
                        )
                    else:
                        attempt = tx.illustrations.begin_next_attempt(
                            scope.id,
                            task_id=task.id,
                            expected_generation_id=gen.id,
                            max_calls=policy.max_calls_per_scope_activation,
                        )
                except IllustrationOwnershipError:
                    return
                except IllustrationLimitError as limit_err:
                    tx.illustrations.fail_scope(scope.id, attempt_id=None, reason_code=limit_err.reason_code)
                    self._mark_task_failed(tx, task.id, limit_err.reason_code)
                    notify_after = self._advance_after_candidates_failure(
                        tx, book_id=book_id, generation_id=gen.id, scope_id=scope.id, reason_code=limit_err.reason_code
                    )
                    break

                if gen.state is IllustrationGenerationState.QUEUED:
                    tx.illustrations.update_generation_state(
                        book_id, gen.id, state=IllustrationGenerationState.RUNNING, reason_code=None
                    )

                block_lookup = self._load_section_blocks(tx, book_id, section_id, snapshot)
                if (first_call and scope.stage is IllustrationScopeStage.CANDIDATES
                        and policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY):
                    entities = _load_entity_payloads(tx, generation_id)
                gen_number = gen.generation_number
                assigned_model = revision.settings.model_for_stage(scope.stage)

            first_call = False
            activation_calls_used += 1

            sizer = self._runtime.sizer_for(
                revision, LLMCallStage.ILLUSTRATION_CHAPTER, scope_stage=scope.stage
            )
            request = IllustrationContext.build(
                scope,
                snapshot,
                revision.settings,
                repair_summary=repair_summary,
                attempt_id=attempt.id,
                generation_number=gen_number,
                assigned_model=assigned_model,
            )
            wire = sizer.measure(request)

            is_composite = bool(scope.summary.get("is_composite", False))
            depth = int(scope.summary.get("depth", 0))
            size_cap = (
                policy.initial_target_bytes
                if (repair_summary is None and is_composite)
                else policy.max_request_bytes
            )
            if wire.size_bytes > size_cap:
                notify_after = self._abort_oversized_or_split(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope=scope,
                    attempt_id=attempt.id,
                    revision=revision,
                    is_composite=is_composite,
                    depth=depth,
                    policy=policy,
                    reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                )
                break

            try:
                client = self._runtime.client_for(
                    revision, LLMCallStage.ILLUSTRATION_CHAPTER, scope_stage=scope.stage
                )
            except IllustrationError as route_err:
                with self._uow.transaction() as tx:
                    tx.illustrations.release_reserved_call(attempt.id, reason_code=route_err.reason_code)
                    tx.illustrations.fail_scope(scope.id, attempt_id=None, reason_code=route_err.reason_code)
                    self._mark_task_failed(tx, task.id, route_err.reason_code)
                    notify_after = self._advance_after_candidates_failure(
                        tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id, reason_code=route_err.reason_code
                    )
                break

            with self._uow.transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                if (
                    gen is None
                    or head.active_generation_id != gen.id
                    or head.settings_id != revision.id
                    or gen.state is IllustrationGenerationState.REVOKED
                ):
                    try:
                        tx.illustrations.release_reserved_call(
                            attempt.id, reason_code=IllustrationReasonCode.STALE_ATTEMPT.value
                        )
                    except IllustrationOwnershipError:
                        pass
                    return
                if stop_unsupported_generation_in_tx(
                    tx, gen, policy_version=revision.settings.policy.policy_version
                ):
                    return
                try:
                    tx.illustrations.mark_attempt_sent(
                        attempt.id,
                        request_sha256=wire.sha256,
                        request_meta={
                            "stage": scope.stage.value,
                            "model": assigned_model,
                            "wire_bytes": wire.size_bytes,
                            "repair_turn": repairs_used,
                        },
                    )
                except IllustrationOwnershipError:
                    return

            response: LLMResponse[Any] | None = None
            validation: _ValidationOutcome | None = None
            call_error: Exception | None = None
            try:
                response = await client.generate(request)
                if response.truncated:
                    raise LLMResponseFormatError(
                        "ответ модели усечён по лимиту токенов", truncated=True
                    )
                payload_for_validation = response.payload
                if scope.stage is IllustrationScopeStage.CANDIDATES:
                    raw_input = scope.summary.get("request_input")
                    if isinstance(raw_input, Mapping):
                        _, alias_to_canonical, _ = encode_wire_id_aliases(scope.stage, raw_input)
                        raw_scene_id = scope.summary.get("scene_id")
                        single_scene_id = (
                            str(raw_scene_id).strip()
                            if raw_scene_id is not None and str(raw_scene_id).strip()
                            else None
                        )
                        payload_for_validation = decode_wire_id_aliases(
                            payload_for_validation,
                            alias_to_canonical,
                            single_scene_id=single_scene_id,
                        )
                if getattr(payload_for_validation, "contract_version", 1) != request.contract_version:
                    validation = _ValidationOutcome(ok=False, repair_reason="неверная версия контракта")
                else:
                    validation = self._validate_response(scope, payload_for_validation, block_lookup, entities)
            except Exception as err:
                call_error = err

            if call_error is not None:
                if response is not None:
                    record_rejection(self._uow, response, call_error)
                if is_context_limit_error(call_error):
                    if is_composite:
                        notify_after = self._handle_post_send_split(
                            book_id=book_id,
                            generation_id=generation_id,
                            task_id=task.id,
                            scope=scope,
                            attempt_id=attempt.id,
                            revision=revision,
                            depth=depth,
                            policy=policy,
                            fail_reason=IllustrationReasonCode.CONTEXT_LIMIT.value,
                        )
                        break
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    )
                    return

                if is_truncated_error(call_error):
                    if is_composite:
                        notify_after = self._handle_post_send_split(
                            book_id=book_id,
                            generation_id=generation_id,
                            task_id=task.id,
                            scope=scope,
                            attempt_id=attempt.id,
                            revision=revision,
                            depth=depth,
                            policy=policy,
                            fail_reason=IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                        )
                        break
                    if self._can_continue_activation(
                        activation_calls_used, scope.id, book_id, policy
                    ):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.FAILED,
                                outcome={
                                    "reason_code": IllustrationReasonCode.PROVIDER_TRUNCATED.value
                                },
                            )
                        repair_summary = (
                            "Предыдущий ответ был обрезан по длине. "
                            "Верни компактный валидный JSON без повторов и лишних пробелов."
                        )
                        continue
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                    )
                    return

                if is_transient_error(call_error):
                    if self._can_continue_activation(activation_calls_used, scope.id, book_id, policy):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.FAILED,
                                outcome={"reason_code": IllustrationReasonCode.PROVIDER_ERROR.value},
                            )
                        decision = self._retry_policy.decide(
                            call_error, attempts=activation_calls_used
                        )
                        await self._sleep(decision.backoff_seconds)
                        continue
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
                    )
                    return

                if isinstance(call_error, LLMResponseFormatError):
                    err_detail = str(call_error)
                    if (
                        repairs_used < policy.max_repair_turns
                        and self._can_continue_activation(activation_calls_used, scope.id, book_id, policy)
                    ):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.REJECTED,
                                outcome={
                                    "reason_code": IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                                    "detail": compact_safe_detail(err_detail, max_bytes=256),
                                },
                            )
                        repairs_used += 1
                        repair_summary = err_detail
                        continue
                    if scope.stage is IllustrationScopeStage.CANDIDATES and is_composite:
                        notify_after = self._handle_post_send_split(
                            book_id=book_id,
                            generation_id=generation_id,
                            task_id=task.id,
                            scope=scope,
                            attempt_id=attempt.id,
                            revision=revision,
                            depth=depth,
                            policy=policy,
                            fail_reason=IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                            detail=err_detail,
                        )
                        break
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        detail=err_detail,
                    )
                    return

                fallback_reason = (
                    IllustrationReasonCode.ROUTE_UNAVAILABLE.value
                    if is_incompatible_route_error(call_error)
                    else IllustrationReasonCode.PROVIDER_ERROR.value
                )
                self._finalize_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=fallback_reason,
                )
                return

            assert validation is not None
            if validation.request_split:
                split_detail = "модель запросила дробление (complete=false)"
                if response is not None:
                    record_rejection(self._uow, response, ResultValidationError(split_detail))
                if is_composite:
                    notify_after = self._handle_post_send_split(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope=scope,
                        attempt_id=attempt.id,
                        revision=revision,
                        depth=depth,
                        policy=policy,
                        fail_reason=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                        detail=split_detail,
                    )
                    break
                self._finalize_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    detail=split_detail,
                )
                return

            if not validation.ok:
                detail_text = validation.repair_reason
                if response is not None:
                    record_rejection(self._uow, response, ResultValidationError(detail_text))
                if (
                    repairs_used < policy.max_repair_turns
                    and self._can_continue_activation(activation_calls_used, scope.id, book_id, policy)
                ):
                    with self._uow.transaction() as tx:
                        tx.illustrations.record_attempt_outcome(
                            attempt.id,
                            state=IllustrationAttemptState.REJECTED,
                            outcome={
                                "reason_code": validation.reason_code,
                                "detail": compact_safe_detail(detail_text, max_bytes=256),
                            },
                        )
                    repairs_used += 1
                    repair_summary = detail_text
                    continue
                if (
                    scope.stage is IllustrationScopeStage.CANDIDATES
                    and is_composite
                    and (validation.split_eligible or len(scope.summary.get("batch_scenes") or ()) > 1)
                ):
                    notify_after = self._handle_post_send_split(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope=scope,
                        attempt_id=attempt.id,
                        revision=revision,
                        depth=depth,
                        policy=policy,
                        fail_reason=validation.reason_code,
                        detail=detail_text,
                    )
                    break
                self._finalize_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=validation.reason_code,
                    detail=detail_text,
                )
                return

            assert validation.payload is not None
            output_sha256 = canonical_sha(validation.payload)
            with self._uow.transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                cur_rev = tx.illustrations.get_settings(book_id, revision.id)
                stale_reason: str | None = None
                if gen is None or gen.state is IllustrationGenerationState.REVOKED:
                    stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
                elif head.active_generation_id != gen.id or head.settings_id != revision.id:
                    stale_reason = IllustrationReasonCode.SETTINGS_CHANGED.value
                elif cur_rev is None or not cur_rev.settings.enabled:
                    stale_reason = IllustrationReasonCode.CHANNEL_DISABLED.value
                elif cur_rev.settings.policy.policy_version != ILLUSTRATION_POLICY_VERSION:
                    stop_unsupported_generation_in_tx(
                        tx, gen, policy_version=cur_rev.settings.policy.policy_version
                    )
                    stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
                else:
                    cur_snap = self._source.snapshot(tx, book_id)
                    if (
                        not cur_snap.compatible
                        or (cur_snap.source_sha256 is not None and cur_snap.source_sha256 != gen.source_sha256)
                        or (
                            gen.manifest_sha256 is not None
                            and cur_snap.manifest_sha256 != gen.manifest_sha256
                        )
                    ):
                        stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value

                if stale_reason is not None:
                    tx.illustrations.record_attempt_outcome(
                        attempt.id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": stale_reason},
                    )
                    finalize_response(self._uow, response, "stale", transaction=tx)
                    if stale_reason == IllustrationReasonCode.SOURCE_CHANGED.value:
                        revoke_active_in_transaction(
                            tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                        )
                    elif stale_reason != IllustrationReasonCode.STALE_ATTEMPT.value:
                        try:
                            tx.illustrations.fail_scope(
                                scope.id, attempt_id=None, reason_code=stale_reason
                            )
                        except IllustrationOwnershipError:
                            pass
                        finalize_generation_state_in_tx(
                            tx, book_id, generation_id, fallback_reason=stale_reason
                        )
                    self._supersede_task(tx, task.id)
                    return

                try:
                    tx.illustrations.accept_scope(
                        scope.id,
                        attempt_id=attempt.id,
                        expected_input_sha256=scope.input_sha256,
                        payload=validation.payload,
                        output_sha256=output_sha256,
                        summary=scope.summary,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt.id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    finalize_response(self._uow, response, "stale", transaction=tx)
                    return

                finalize_response(self._uow, response, "accepted", transaction=tx)

                assert gen is not None
                if self._advance_section(
                    tx, gen, revision, cur_snap, section_id, id_factory=self._id_factory
                ):
                    notify_after = True
                else:
                    finalize_generation_state_in_tx(tx, book_id, gen.id)
                self._mark_task_succeeded(tx, task.id)
                break

        if notify_after and self._notify_work_available is not None:
            self._notify_work_available()

    def _validate_response(
        self,
        scope: IllustrationScope,
        payload: Any,
        block_lookup: Mapping[str, tuple[int, int, DocumentBlock]],
        entities: Sequence[Mapping[str, Any]] = (),
    ) -> _ValidationOutcome:
        if scope.stage is IllustrationScopeStage.CANDIDATES:
            if not isinstance(payload, (IllustrationCandidatesResponse, IllustrationCandidatesV2Response)):
                return _ValidationOutcome(ok=False, repair_reason="ожидался ответ кандидатов")
            return self._validate_candidates(scope, payload, block_lookup, entities)
        if scope.stage is IllustrationScopeStage.SELECTION:
            if not isinstance(payload, IllustrationSelectionResponse):
                return _ValidationOutcome(ok=False, repair_reason="ожидался ответ отбора")
            return self._validate_selection(scope, payload)
        return _ValidationOutcome(ok=False, repair_reason="неподдерживаемый этап отбора")

    def _validate_candidates(
        self,
        scope: IllustrationScope,
        dto: IllustrationCandidatesResponse | IllustrationCandidatesV2Response,
        block_lookup: Mapping[str, tuple[int, int, DocumentBlock]],
        entities: Sequence[Mapping[str, Any]] = (),
    ) -> _ValidationOutcome:
        if not dto.complete:
            return _ValidationOutcome(ok=False, request_split=True)

        expected_units = set(str(u) for u in scope.summary.get("expected_source_unit_ids", ()))
        covered = set(dto.covered_source_unit_ids)
        if covered != expected_units:
            ordered_blocks_set = {str(b) for b in scope.summary.get("ordered_block_ids", ())}
            if not (
                len(ordered_blocks_set) == len(expected_units)
                and covered == ordered_blocks_set
            ):
                missing = sorted(expected_units - covered)
                extra = sorted(covered - expected_units)
                parts = [
                    "неполный или лишний covered_source_unit_ids при complete=true — "
                    "перечисли ВСЕ source_unit_id из blocks (включая блоки без событий)"
                ]
                if missing:
                    parts.append(f"пропущены={missing[:4]}")
                if extra:
                    parts.append(f"лишние={extra[:4]}")
                return _ValidationOutcome(
                    ok=False,
                    repair_reason="; ".join(parts),
                    split_eligible=True,
                )

        expected_scene_id = str(scope.summary.get("scene_id", ""))
        if dto.scene_id != expected_scene_id:
            return _ValidationOutcome(
                ok=False,
                repair_reason=f"scene_id должен быть {expected_scene_id}",
            )

        max_candidates = int(scope.summary.get("max_candidates", 2))
        if len(dto.events) > max_candidates:
            return _ValidationOutcome(
                ok=False,
                repair_reason=f"не более {max_candidates} событий на сцену",
            )

        if not dto.events:
            reason = (dto.zero_reason_ru or "").strip()
            if not reason:
                return _ValidationOutcome(
                    ok=False,
                    repair_reason="при пустом списке событий требуется непустая zero_reason_ru",
                )
            return _ValidationOutcome(
                ok=True,
                payload={
                    "schema_version": dto.contract_version,
                    "scene_id": expected_scene_id,
                    "cards": [],
                    "zero_reason_ru": reason,
                },
            )

        ordered_blocks = [str(b) for b in scope.summary.get("ordered_block_ids", ())]
        allowed_blocks = set(ordered_blocks)
        pos_by_block_id = {bid: idx for idx, bid in enumerate(ordered_blocks)}
        section_id = str(scope.section_id or "")
        scene_start = str(scope.summary.get("scene_start_block_id", ""))
        scene_end = str(scope.summary.get("scene_end_block_id", ""))
        scene_end_idx = pos_by_block_id.get(scene_end, len(ordered_blocks) - 1)
        scene_by_block = {
            str(bid): bs
            for bs in (scope.summary.get("batch_scenes") or ())
            if isinstance(bs, Mapping)
            for bid in bs.get("block_ids", ())
        }
        cards: list[dict[str, Any]] = []
        seen_local_ids: set[str] = set()

        occurrences_by_block: dict[str, list[Mapping[str, Any]]] = {}
        person_entities_by_name: dict[str, list[tuple[Mapping[str, Any], str]]] = {}
        for entity in entities:
            if entity["entity_kind"] == "person":
                for occ in entity.get("occurrences", ()):
                    if occ["block_id"] in allowed_blocks:
                        occurrences_by_block.setdefault(occ["block_id"], []).append(occ)
                if entity.get("occurrences"):
                    alias_positions = entity.get("alias_first_positions")
                    default_pos = str(entity.get("first_position_key") or "")
                    seen_norms: set[str] = set()
                    raw_names = [entity.get("canonical_name", ""), *(entity.get("aliases") or ())]
                    for raw_name in raw_names:
                        if not isinstance(raw_name, str):
                            continue
                        norm = " ".join(raw_name.strip().casefold().split())
                        if not norm or norm in seen_norms:
                            continue
                        seen_norms.add(norm)
                        alias_pos = (
                            str(alias_positions.get(raw_name, default_pos))
                            if isinstance(alias_positions, Mapping)
                            else default_pos
                        )
                        person_entities_by_name.setdefault(norm, []).append((entity, alias_pos))

        def _validate_event(
            ev: Any,
        ) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
            if ev.event_id in seen_local_ids:
                return None, (
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                    f"дублируется event_id {ev.event_id}",
                )
            if not ev.significance_ru.strip():
                return None, (
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                    f"для события {ev.event_id} требуется непустое significance_ru",
                )
            anchored = isinstance(ev, IllustrationCandidateEventV2DTO)
            quotes = (ev.action,) if anchored else ev.quote_anchors
            if not quotes:
                return None, (
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                    f"для события {ev.event_id} требуется хотя бы одна цитатная опора",
                )

            resolved_anchors: list[SelectedAnchor] = []
            action_known_at: str | None = None
            for qa in quotes:
                if qa.block_id not in allowed_blocks or qa.block_id not in block_lookup:
                    return None, (
                        IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        f"опора события {ev.event_id} ссылается на недопустимый блок {qa.block_id}",
                    )
                sec_order, blk_order, blk = block_lookup[qa.block_id]
                if anchored:
                    res = resolve_text_evidence(
                        blk, ev.action, section_order=sec_order, block_order=blk_order,
                    )
                    if res.status != "resolved":
                        return None, (
                            IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                            text_evidence_repair_reason(res, ev.action, subject=f"Действие события {ev.event_id}"),
                        )
                else:
                    res = resolve_quote_anchor(
                        blk, qa.quote, section_order=sec_order, block_order=blk_order,
                    )
                if res.status == "ambiguous":
                    return None, (
                        IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        f"цитата события {ev.event_id} повторяется в блоке {qa.block_id}; дай более длинную уникальную подстроку",
                    )
                if res.status != "resolved" or res.anchor is None or res.position_key is None:
                    return None, (
                        IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        f"цитата события {ev.event_id} не найдена в блоке {qa.block_id}",
                    )
                action_known_at = res.known_at_position_key
                resolved_anchors.append(
                    SelectedAnchor(
                        block_id=res.anchor.block_id,
                        start=res.anchor.start,
                        end=res.anchor.end,
                        quote=res.anchor.quote,
                        position_key=res.position_key,
                    )
                )

            event_pos = max(a.position_key for a in resolved_anchors)
            participant_names: dict[str, str] = {}
            if anchored:
                assert action_known_at is not None
                event_pos = action_known_at
                participants = []
                for evidence in ev.participants:
                    if evidence.block_id not in allowed_blocks or evidence.block_id not in block_lookup:
                        return None, (
                            IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                            "недопустимый блок участника",
                        )
                    sec_order, blk_order, blk = block_lookup[evidence.block_id]
                    hit = resolve_text_evidence(
                        blk, evidence, section_order=sec_order, block_order=blk_order,
                    )
                    if hit.anchor is None or hit.known_at_position_key is None:
                        return None, (
                            IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                            text_evidence_repair_reason(hit, evidence, subject=f"Участник события {ev.event_id}"),
                        )
                    if hit.known_at_position_key > event_pos:
                        return None, (
                            IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                            "нужна точная опора участника до конца действия",
                        )
                    participants.append(hit)
                participants.sort(key=lambda hit: hit.position_key or "")
                for hit in participants:
                    assert hit.anchor is not None
                    anchor = hit.anchor
                    key = occurrence_key(anchor, "person")
                    section_order, block_order, _ = block_lookup[anchor.block_id]
                    containing = [
                        occ for occ in occurrences_by_block.get(anchor.block_id, ())
                        if occ["char_start"] <= anchor.start and anchor.end <= occ["char_end"]
                        and format_position_key(section_order, block_order, occ["char_end"]) <= event_pos
                    ]
                    matches = [occ for occ in containing if occ["occurrence_key"] == key] or containing
                    if not matches:
                        # Fallback: EXTRACT records only a subset of character mentions; if the
                        # verbatim quote in this block unambiguously names a single registered
                        # person entity already introduced at <= event_pos, bind to its canonical
                        # occurrence so downstream card/anchor grounding remains exact.
                        norm_quote = " ".join(anchor.quote.strip().casefold().split())
                        eligible = [
                            ent
                            for ent, alias_pos in person_entities_by_name.get(norm_quote, ())
                            if not alias_pos or alias_pos <= event_pos
                        ]
                        if len(eligible) == 1:
                            matches = [eligible[0]["occurrences"][0]]
                        elif len(eligible) > 1:
                            rich = [ent for ent in eligible if _entity_is_rich(ent)]
                            others = [ent for ent in eligible if not _entity_is_rich(ent)]
                            if len(rich) == 1 and all(
                                _entity_is_zero_fact_singleton(ent) for ent in others
                            ):
                                matches = [rich[0]["occurrences"][0]]
                    if len(matches) != 1:
                        return None, (
                            IllustrationReasonCode.PARTICIPANT_UNRESOLVED.value,
                            (
                                f"укажи точное упоминание участника (не удалось сопоставить «{anchor.quote}»), "
                                "которое однозначно относится к персонажу"
                            ),
                        )
                    participant_names.setdefault(matches[0]["occurrence_key"], anchor.quote)

            matched_scene = scene_by_block.get(resolved_anchors[-1].block_id)
            ev_scene_id = str(matched_scene["scene_id"]) if matched_scene is not None else expected_scene_id
            ev_scene_start = str(matched_scene["scene_start_block_id"]) if matched_scene is not None else scene_start
            ev_scene_end = str(matched_scene["scene_end_block_id"]) if matched_scene is not None else scene_end
            ev_scene_end_idx = pos_by_block_id.get(ev_scene_end, scene_end_idx)
            insert_after_candidate = (
                ev.insert_after_block_id.strip() if ev.insert_after_block_id else None
            )
            if insert_after_candidate is not None:
                last_anchor_idx = max(pos_by_block_id[a.block_id] for a in resolved_anchors)
                cand_idx = pos_by_block_id.get(insert_after_candidate)
                if (
                    cand_idx is None
                    or insert_after_candidate not in block_lookup
                    or cand_idx < last_anchor_idx
                    or cand_idx > ev_scene_end_idx
                ):
                    return None, (
                        IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        (
                            f"insert_after_block_id {insert_after_candidate} для события {ev.event_id} "
                            "должен быть текстовым блоком этой сцены не раньше последней цитатной опоры"
                        ),
                    )
            cand_hash = canonical_sha(
                {
                    "section_id": section_id,
                    "scene_id": ev_scene_id,
                    "event_pos": event_pos,
                    "title": ev.title_ru.strip(),
                    "event": ev.event_ru.strip(),
                    "anchors": [a.to_dict() for a in resolved_anchors],
                    **({"participants": list(participant_names)} if anchored else {}),
                }
            )[:12]
            card = SelectedMomentCard(
                candidate_id=f"cand-{cand_hash}",
                section_id=section_id,
                scene_id=ev_scene_id,
                title_ru=ev.title_ru.strip(),
                event_ru=ev.event_ru.strip(),
                significance_ru=ev.significance_ru.strip(),
                reason_ru=ev.significance_ru.strip(),
                event_kind=ev.event_kind.strip(),
                event_position_key=event_pos,
                anchors=tuple(resolved_anchors),
                insert_after_block_id=insert_after_candidate,
                participant_names=(
                    tuple(participant_names.values()) if anchored
                    else tuple(n.strip() for n in ev.participant_names if n.strip())
                ),
                participant_occurrence_keys=tuple(participant_names),
                location_names=tuple(n.strip() for n in ev.location_names if n.strip()),
                scene_start_block_id=ev_scene_start,
                scene_end_block_id=ev_scene_end,
            )
            return card.to_dict(), None

        dropped_events: list[dict[str, str]] = []
        first_error: tuple[str, str] | None = None
        for ev in dto.events:
            card_dict, ev_error = _validate_event(ev)
            if ev_error is not None:
                reason_code, repair_reason = ev_error
                if first_error is None:
                    first_error = ev_error
                dropped_events.append(
                    {
                        "event_id": ev.event_id,
                        "reason_code": reason_code,
                        "detail": compact_safe_detail(repair_reason, max_bytes=256),
                    }
                )
                continue
            assert card_dict is not None
            seen_local_ids.add(ev.event_id)
            cards.append(card_dict)

        if not cards:
            assert first_error is not None
            fail_reason_code, fail_repair_reason = first_error
            return _ValidationOutcome(
                ok=False,
                reason_code=fail_reason_code,
                repair_reason=fail_repair_reason,
            )

        payload: dict[str, Any] = {
            "schema_version": dto.contract_version,
            "scene_id": expected_scene_id,
            "cards": cards,
            "zero_reason_ru": None,
        }
        if dropped_events:
            payload["dropped_events"] = dropped_events
        return _ValidationOutcome(ok=True, payload=payload)

    def _validate_selection(
        self,
        scope: IllustrationScope,
        dto: IllustrationSelectionResponse,
    ) -> _ValidationOutcome:
        expected_ids = [str(cid) for cid in scope.summary.get("expected_candidate_ids", ())]
        expected_set = set(expected_ids)
        group_cap = int(scope.summary.get("group_cap", 1))

        selected = list(dto.selected_candidate_ids)
        if len(set(selected)) != len(selected):
            return _ValidationOutcome(
                ok=False, repair_reason="повторяющиеся candidate_id в selected_candidate_ids"
            )
        unknown = [cid for cid in selected if cid not in expected_set]
        if unknown:
            return _ValidationOutcome(
                ok=False,
                repair_reason=f"выдуманные candidate_id вне группы: {unknown[:4]}",
            )
        if len(selected) > group_cap:
            return _ValidationOutcome(
                ok=False,
                repair_reason=f"выбрано больше допустимого лимита group_cap={group_cap}",
            )

        sel_reason_map: dict[str, str] = {}
        for item in dto.selection_reasons_ru:
            if item.candidate_id not in expected_set:
                return _ValidationOutcome(
                    ok=False,
                    repair_reason=f"неизвестный candidate_id в selection_reasons_ru: {item.candidate_id}",
                )
            if item.reason_ru.strip():
                sel_reason_map[item.candidate_id] = item.reason_ru.strip()

        rej_reason_map: dict[str, str] = {}
        for item in dto.rejected_reasons_ru:
            if item.candidate_id not in expected_set:
                return _ValidationOutcome(
                    ok=False,
                    repair_reason=f"неизвестный candidate_id в rejected_reasons_ru: {item.candidate_id}",
                )
            if item.reason_ru.strip():
                rej_reason_map[item.candidate_id] = item.reason_ru.strip()

        if not selected:
            zero_reason = (dto.zero_reason_ru or "").strip()
            if not zero_reason:
                return _ValidationOutcome(
                    ok=False,
                    repair_reason="при пустом отборе (0 кандидатов) требуется непустая zero_reason_ru",
                )
        else:
            missing_reasons = [cid for cid in selected if cid not in sel_reason_map]
            if missing_reasons:
                return _ValidationOutcome(
                    ok=False,
                    repair_reason=f"отсутствуют selection_reasons_ru для {missing_reasons[:4]}",
                )

        return _ValidationOutcome(
            ok=True,
            payload={
                "schema_version": 1,
                "selected_candidate_ids": selected,
                "selection_reasons_ru": sel_reason_map,
                "rejected_reasons_ru": rej_reason_map,
                "zero_reason_ru": (dto.zero_reason_ru or "").strip() or None,
            },
        )

    def _advance_section(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot,
        section_id: str,
        *,
        id_factory: Callable[[], str],
    ) -> bool:
        """Advance `CANDIDATES -> tournament SELECTION rounds -> finalized SelectedMoments`."""
        entry = next((e for e in snapshot.entries if e.section_id == section_id), None)
        if entry is None or entry.skipped:
            return False

        sec_scopes = tx.illustrations.list_scopes(generation.id, section_id=section_id)
        if any(
            s.stage is IllustrationScopeStage.CHAPTER
            and s.state is IllustrationScopeState.ACCEPTED
            for s in sec_scopes
        ):
            return False

        cand_leaves = [
            s
            for s in sec_scopes
            if s.stage is IllustrationScopeStage.CANDIDATES
            and s.state is not IllustrationScopeState.SPLIT
        ]
        if not cand_leaves or any(
            s.state in {IllustrationScopeState.PENDING, IllustrationScopeState.RUNNING}
            for s in cand_leaves
        ):
            return False
        accepted_cands = [s for s in cand_leaves if s.state is IllustrationScopeState.ACCEPTED]
        has_failed_cands = any(s.state is IllustrationScopeState.FAILED for s in cand_leaves)
        if not accepted_cands:
            return False

        cand_set_sha = canonical_sha(
            [
                {"scope_key": s.scope_key, "output_sha256": s.output_sha256}
                for s in sorted(accepted_cands, key=lambda sc: sc.scope_key)
            ]
        )[:12]

        all_sel_scopes = [s for s in sec_scopes if s.stage is IllustrationScopeStage.SELECTION]
        active_sel_scopes = [
            s for s in all_sel_scopes if s.state is not IllustrationScopeState.SKIPPED
        ]
        if active_sel_scopes and any(
            (stored := s.summary.get("cand_set_sha")) is not None and stored != cand_set_sha
            for s in active_sel_scopes
        ):
            skip_scopes_and_supersede_tasks(tx, generation.book_id, active_sel_scopes)
            active_sel_scopes = []

        if any(
            s.state is IllustrationScopeState.ACCEPTED and _is_final_selection_scope(s, section_id)
            for s in active_sel_scopes
        ):
            if self._on_selection_ready is not None:
                return bool(
                    self._on_selection_ready(tx, generation, revision, snapshot, section_id)
                )
            return False

        sel_scopes = [
            s for s in active_sel_scopes if not _is_final_selection_scope(s, section_id)
        ]
        selection_pass = (
            max(int(s.summary.get("selection_pass", 0)) for s in active_sel_scopes)
            if active_sel_scopes
            else (
                max(int(s.summary.get("selection_pass", 0)) for s in all_sel_scopes) + 1
                if all_sel_scopes
                else 0
            )
        )

        max_per_chapter = effective_chapter_illustration_cap(
            revision.settings.max_per_chapter,
            len(entry.block_digests),
            len(entry.scenes),
        )

        if not sel_scopes:
            # Collect & deduplicate all candidate cards from accepted CANDIDATES leaves.
            raw_cards: list[SelectedMomentCard] = []
            cand_zero_reasons: list[str] = []
            for s in sorted(accepted_cands, key=lambda sc: sc.scope_key):
                payload = s.payload or {}
                for raw_c in payload.get("cards", ()):
                    raw_cards.append(SelectedMomentCard.from_dict(raw_c))
                zr = payload.get("zero_reason_ru")
                if isinstance(zr, str) and zr.strip():
                    cand_zero_reasons.append(zr.strip())

            deduped, _rejected = deduplicate_candidates(raw_cards)
            if not deduped:
                if has_failed_cands:
                    return False
                consolidated = "; ".join(dict.fromkeys(cand_zero_reasons)) or _DEFAULT_ZERO_REASON_RU
                self._persist_final_selection(
                    tx,
                    generation,
                    revision,
                    entry,
                    SelectedMoments(
                        section_id=section_id,
                        winners=(),
                        shortlist=(),
                        zero_reason_ru=consolidated,
                    ),
                    cand_set_sha=cand_set_sha,
                    selection_pass=selection_pass,
                )
                if self._on_selection_ready is not None:
                    return bool(
                        self._on_selection_ready(tx, generation, revision, snapshot, section_id)
                    )
                return False

            # Schedule round 0 (editorial gate if count <= max_per_chapter) or round 1 (tournament).
            if len(deduped) <= max_per_chapter:
                return self._schedule_selection_round(
                    tx,
                    generation=generation,
                    revision=revision,
                    snapshot=snapshot,
                    entry=entry,
                    round_num=0,
                    cards=deduped,
                    prior_shortlist=(),
                    prior_zero_reasons=cand_zero_reasons,
                    is_final_gate=True,
                    id_factory=id_factory,
                    cand_set_sha=cand_set_sha,
                    selection_pass=selection_pass,
                )
            return self._schedule_selection_round(
                tx,
                generation=generation,
                revision=revision,
                snapshot=snapshot,
                entry=entry,
                round_num=1,
                cards=deduped,
                prior_shortlist=(),
                prior_zero_reasons=cand_zero_reasons,
                is_final_gate=False,
                id_factory=id_factory,
                cand_set_sha=cand_set_sha,
                selection_pass=selection_pass,
            )

        # Find highest round scheduled so far.
        rounds = [int(s.summary.get("round", 0)) for s in sel_scopes]
        cur_round = max(rounds)
        cur_round_leaves = [
            s
            for s in sel_scopes
            if int(s.summary.get("round", 0)) == cur_round
            and s.state is not IllustrationScopeState.SPLIT
        ]
        if not cur_round_leaves or any(
            s.state is not IllustrationScopeState.ACCEPTED for s in cur_round_leaves
        ):
            return False

        # All groups in `cur_round` are ACCEPTED -> aggregate winners, carried singletons, and LIFO losers!
        ordered_leaves = sorted(cur_round_leaves, key=lambda sc: sc.scope_key)
        prev_cards_by_id: dict[str, SelectedMomentCard] = {}
        next_cards: list[SelectedMomentCard] = []
        round_losers: list[SelectedMomentCard] = []
        carried: list[SelectedMomentCard] = []
        prior_shortlist: list[SelectedMomentCard] = []
        zero_reasons: list[str] = []

        first_summary = ordered_leaves[0].summary
        for c_raw in first_summary.get("carried_singletons", ()):
            carried.append(SelectedMomentCard.from_dict(c_raw))
        for s_raw in first_summary.get("prior_shortlist", ()):
            prior_shortlist.append(SelectedMomentCard.from_dict(s_raw))
        for zr in first_summary.get("prior_zero_reasons", ()):
            if isinstance(zr, str) and zr.strip():
                zero_reasons.append(zr.strip())

        total_prev_in_groups = 0
        for leaf in ordered_leaves:
            group_cards = [
                SelectedMomentCard.from_dict(c_raw) for c_raw in leaf.summary.get("cards", ())
            ]
            total_prev_in_groups += len(group_cards)
            by_id = {c.candidate_id: c for c in group_cards}
            prev_cards_by_id.update(by_id)
            payload = leaf.payload or {}
            sel_ids = [str(cid) for cid in payload.get("selected_candidate_ids", ())]
            sel_reasons = payload.get("selection_reasons_ru", {})
            sel_set = set(sel_ids)
            for cid in sel_ids:
                card = by_id[cid]
                reason_ru = str(sel_reasons.get(cid) or card.significance_ru).strip()
                next_cards.append(replace(card, reason_ru=reason_ru))
            for card in group_cards:
                if card.candidate_id not in sel_set:
                    round_losers.append(card)
            zr = payload.get("zero_reason_ru")
            if isinstance(zr, str) and zr.strip():
                zero_reasons.append(zr.strip())

        # Combine group winners + carried singletons in deterministic order.
        next_cards.extend(carried)
        next_cards.sort(key=lambda c: (c.event_position_key, c.candidate_id))
        round_losers.sort(key=lambda c: (c.event_position_key, c.candidate_id))

        # Strict progress check on tournament rounds (cur_round >= 1).
        prev_total = total_prev_in_groups + len(carried)
        if cur_round >= 1 and len(next_cards) >= prev_total:
            # Should be mathematically impossible due to group_cap = min(max_per_chapter, g-1),
            # but guard defensively per ALG-03.
            tx.illustrations.fail_scope(
                ordered_leaves[0].id,
                attempt_id=None,
                reason_code=IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
            )
            self._refresh_generation_state(
                tx,
                generation.book_id,
                generation.id,
                IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
            )
            return False

        # Prepend round losers to shortlist (LIFO by elimination round!).
        updated_shortlist = [*round_losers, *prior_shortlist][:_MAX_SHORTLIST]

        if not next_cards:
            if has_failed_cands:
                return False
            consolidated = "; ".join(dict.fromkeys(zero_reasons)) or _DEFAULT_ZERO_REASON_RU
            self._persist_final_selection(
                tx,
                generation,
                revision,
                entry,
                SelectedMoments(
                    section_id=section_id,
                    winners=(),
                    shortlist=(),
                    zero_reason_ru=consolidated,
                ),
                cand_set_sha=cand_set_sha,
                selection_pass=selection_pass,
            )
            if self._on_selection_ready is not None:
                return bool(
                    self._on_selection_ready(tx, generation, revision, snapshot, section_id)
                )
            return False

        if len(next_cards) > max_per_chapter:
            return self._schedule_selection_round(
                tx,
                generation=generation,
                revision=revision,
                snapshot=snapshot,
                entry=entry,
                round_num=cur_round + 1,
                cards=next_cards,
                prior_shortlist=updated_shortlist,
                prior_zero_reasons=zero_reasons,
                is_final_gate=False,
                id_factory=id_factory,
                cand_set_sha=cand_set_sha,
                selection_pass=selection_pass,
            )

        # Count is now in 1..max_per_chapter (and editorial gate or tournament round ran) -> diversity check!
        consolidated_zero = "; ".join(dict.fromkeys(zero_reasons)) or None
        block_order_by_id = {bid: idx for idx, bid in enumerate(entry.block_digests)}
        final_winners, final_shortlist, final_zero = enforce_intra_chapter_diversity(
            next_cards,
            updated_shortlist,
            zero_reason_ru=consolidated_zero,
            block_order_by_id=block_order_by_id,
            min_block_gap=effective_min_block_gap(len(entry.block_digests), max_per_chapter),
        )
        self._persist_final_selection(
            tx,
            generation,
            revision,
            entry,
            SelectedMoments(
                section_id=section_id,
                winners=final_winners,
                shortlist=final_shortlist,
                zero_reason_ru=final_zero,
            ),
            cand_set_sha=cand_set_sha,
            selection_pass=selection_pass,
        )
        if self._on_selection_ready is not None:
            return bool(
                self._on_selection_ready(tx, generation, revision, snapshot, section_id)
            )
        return False

    def _schedule_selection_round(
        self,
        tx: UnitOfWork,
        *,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot,
        entry: SectionManifestEntry,
        round_num: int,
        cards: Sequence[SelectedMomentCard],
        prior_shortlist: Sequence[SelectedMomentCard],
        prior_zero_reasons: Sequence[str],
        is_final_gate: bool,
        id_factory: Callable[[], str],
        cand_set_sha: str | None = None,
        selection_pass: int = 0,
    ) -> bool:
        policy = revision.settings.policy
        max_per_chapter = effective_chapter_illustration_cap(
            revision.settings.max_per_chapter,
            len(entry.block_digests),
            len(entry.scenes),
        )
        sizer = self._runtime.sizer_for(
            revision,
            LLMCallStage.ILLUSTRATION_CHAPTER,
            scope_stage=IllustrationScopeStage.SELECTION,
        )
        route_id = self._runtime.route_id()
        sel_priority_keys = frozenset(
            k
            for raw in (
                *(n for c in cards for n in (*c.participant_names, *c.location_names)),
                *(p for sc in entry.scenes for p in (*sc.participants, sc.location)),
            )
            if raw and (k := glossary_key(str(raw)))
        )
        selection_glossary_terms_ru = _collect_book_glossary_terms_ru(
            tx, generation.book_id, generation_id=generation.id,
            max_section_order=entry.order, priority_keys=sel_priority_keys,
        )

        def _build_group_req(
            group_cards: Sequence[SelectedMomentCard],
            *,
            gcap_override: int | None = None,
            cur_glossary: Mapping[str, str] | None = None,
        ) -> LLMRequest[Any]:
            gcap = (
                gcap_override
                if gcap_override is not None
                else (
                    min(max_per_chapter, len(group_cards))
                    if is_final_gate
                    else max(1, min(max_per_chapter, len(group_cards) - 1))
                )
            )
            payload: dict[str, Any] = {
                "section_id": entry.section_id,
                "section_title": entry.title,
                "round": round_num,
                "group_cap": gcap,
                "candidates": [_compact_card_for_selection(c) for c in group_cards],
                **({"glossary_terms_ru": dict(cur_glossary)} if cur_glossary else {}),
            }
            return IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_SELECTION,
                stage=IllustrationScopeStage.SELECTION,
                input_payload=payload,
                book_id=snapshot.book_id,
                conditions_id=snapshot.conditions_id,
                policy=policy,
            )

        raw_groups = pack_items_by_wire_budget(
            cards,
            build_request=_build_group_req,
            sizer=sizer,
            target_bytes=policy.initial_target_bytes,
            max_items=policy.selection_fan_in,
        )

        if is_final_gate:
            # Final gate for 1..max_per_chapter cards: must fit in 1 group (or fail atomic_input_too_large).
            if len(raw_groups) == 1:
                g = raw_groups[0]
                if sizer.measure(_build_group_req(g)).size_bytes > policy.max_request_bytes:
                    self._fail_selection_atomic(
                        tx, generation, entry, round_num,
                        cand_set_sha=cand_set_sha, selection_pass=selection_pass,
                    )
                    return False
                eval_groups = [g]
                carried_singletons: list[SelectedMomentCard] = []
            else:
                # Even small set <= max_per_chapter split across bytes -> check if every group has size 1.
                if all(len(g) == 1 for g in raw_groups):
                    self._fail_selection_atomic(
                        tx, generation, entry, round_num,
                        cand_set_sha=cand_set_sha, selection_pass=selection_pass,
                    )
                    return False
                eval_groups = [g for g in raw_groups if len(g) >= 2]
                carried_singletons = [g[0] for g in raw_groups if len(g) == 1]
        else:
            # Tournament round: every group having size 1 means zero progress possible -> atomic_input_too_large!
            if all(len(g) == 1 for g in raw_groups):
                self._fail_selection_atomic(
                    tx, generation, entry, round_num,
                    cand_set_sha=cand_set_sha, selection_pass=selection_pass,
                )
                return False
            eval_groups = [g for g in raw_groups if len(g) >= 2]
            carried_singletons = [g[0] for g in raw_groups if len(g) == 1]

        prefix = _selection_key_prefix(entry.section_id, selection_pass)
        specs: list[IllustrationScopeSpec] = []
        for g_idx, g_cards in enumerate(eval_groups):
            g_cap = (
                min(max_per_chapter, len(g_cards))
                if (is_final_gate and len(eval_groups) == 1 and not carried_singletons)
                else min(max_per_chapter, len(g_cards) - 1)
            )
            group_glossary = (
                fit_glossary_terms_to_wire_budget(
                    selection_glossary_terms_ru,
                    build_request=lambda g, _gc=g_cards, _gcap=g_cap: _build_group_req(
                        _gc, gcap_override=_gcap, cur_glossary=g
                    ),
                    sizer=sizer,
                    target_bytes=policy.initial_target_bytes,
                )
                if selection_glossary_terms_ru
                else {}
            )
            scope_key = f"{prefix}:r{round_num}:g{g_idx:03d}"
            draft = _build_selection_scope_spec(
                section_id=entry.section_id, section_order=entry.order, section_title=entry.title,
                scope_key=scope_key, round_num=round_num, group_idx=g_idx, cards=g_cards,
                group_cap=g_cap, depth=0, revision=revision, route_id=route_id,
                chapter_cap=max_per_chapter,
                carried_singletons=carried_singletons if g_idx == 0 else (),
                prior_shortlist=prior_shortlist if g_idx == 0 else (),
                prior_zero_reasons=prior_zero_reasons if g_idx == 0 else (),
                glossary_terms_ru=group_glossary,
                cand_set_sha=cand_set_sha,
                selection_pass=selection_pass,
            )
            reusable = tx.illustrations.find_reusable_scope(
                generation.book_id, stage=IllustrationScopeStage.SELECTION, input_sha256=draft.input_sha256
            )
            if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
                draft = replace(
                    draft, state=IllustrationScopeState.ACCEPTED, payload=reusable.payload,
                    output_sha256=reusable.output_sha256,
                    summary={**draft.summary, "reused_from_scope_id": reusable.id},
                )
            specs.append(draft)

        created = tx.illustrations.upsert_scopes(generation.id, specs)
        dispatched = False
        for scope in created:
            if scope.state is IllustrationScopeState.PENDING:
                dispatch_scope_task(
                    tx,
                    scope,
                    generation_id=generation.id,
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    id_factory=id_factory,
                    book_id=generation.book_id,
                )
                dispatched = True
        if not dispatched:
            # All selection scopes in this round were reused -> advance immediately!
            return self._advance_section(
                tx, generation, revision, snapshot, entry.section_id, id_factory=id_factory
            )
        return True

    def _fail_selection_atomic(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        entry: SectionManifestEntry,
        round_num: int,
        *,
        cand_set_sha: str | None = None,
        selection_pass: int = 0,
    ) -> None:
        prefix = _selection_key_prefix(entry.section_id, selection_pass)
        spec = IllustrationScopeSpec(
            stage=IllustrationScopeStage.SELECTION,
            scope_key=f"{prefix}:r{round_num}:atomic_fail",
            input_sha256=canonical_sha(
                {"section_id": entry.section_id, "round": round_num, "error": "atomic_input_too_large"}
            ),
            section_id=entry.section_id,
            section_order=entry.order,
            section_title=entry.title,
            state=IllustrationScopeState.FAILED,
            reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
            summary={
                "round": round_num,
                "kind": "atomic_fail",
                **({"cand_set_sha": cand_set_sha} if cand_set_sha is not None else {}),
                **({"selection_pass": selection_pass} if selection_pass > 0 else {}),
            },
        )
        tx.illustrations.upsert_scopes(generation.id, [spec])
        self._refresh_generation_state(
            tx,
            generation.book_id,
            generation.id,
            IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
        )

    def _persist_final_selection(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        entry: SectionManifestEntry,
        selected: SelectedMoments,
        *,
        cand_set_sha: str | None = None,
        selection_pass: int = 0,
    ) -> None:
        payload = {
            "schema_version": (
                2 if revision.settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY else 1
            ),
            "section_id": selected.section_id,
            "winners": [w.to_dict() for w in selected.winners],
            "shortlist": [s.to_dict() for s in selected.shortlist],
            "zero_reason_ru": selected.zero_reason_ru,
        }
        output_sha = canonical_sha(payload)
        prefix = _selection_key_prefix(entry.section_id, selection_pass)
        spec = IllustrationScopeSpec(
            stage=IllustrationScopeStage.SELECTION,
            scope_key=f"{prefix}:final",
            input_sha256=canonical_sha(
                {
                    "section_id": entry.section_id,
                    "settings_id": revision.id,
                    "output_sha": output_sha,
                }
            ),
            section_id=entry.section_id,
            section_order=entry.order,
            section_title=entry.title,
            state=IllustrationScopeState.ACCEPTED,
            payload=payload,
            output_sha256=output_sha,
            summary={
                "kind": "final_selection",
                "winner_count": len(selected.winners),
                "shortlist_count": len(selected.shortlist),
                **({"cand_set_sha": cand_set_sha} if cand_set_sha is not None else {}),
                **({"selection_pass": selection_pass} if selection_pass > 0 else {}),
            },
        )
        tx.illustrations.upsert_scopes(generation.id, [spec])

    def _split_children_for_scope(
        self,
        scope: IllustrationScope,
        revision: IllustrationSettingsRevision,
        depth: int,
    ) -> list[IllustrationScopeSpec] | None:
        route_id = self._runtime.route_id()
        req_input = scope.summary.get("request_input", {})
        if not isinstance(req_input, Mapping):
            return None
        section_id = str(scope.section_id or "")
        section_order = 0 if scope.section_order is None else scope.section_order
        section_title = scope.section_title or ""

        if scope.stage is IllustrationScopeStage.CANDIDATES:
            blocks = [thaw(b) for b in req_input.get("blocks", ())]
            known_characters = [str(n) for n in req_input.get("known_characters", ())]
            known_locations = [str(n) for n in req_input.get("known_locations", ())]
            raw_known_aliases = req_input.get("known_entity_aliases")
            known_entity_aliases = (
                {str(k): [str(a) for a in v] for k, v in raw_known_aliases.items() if isinstance(v, (list, tuple)) and v}
                if isinstance(raw_known_aliases, Mapping)
                else None
            )
            raw_glossary = req_input.get("glossary_terms_ru")
            glossary_terms_ru = (
                {str(k): str(v) for k, v in raw_glossary.items()}
                if isinstance(raw_glossary, Mapping) and raw_glossary
                else None
            )
            raw_batch_scenes = scope.summary.get("batch_scenes")
            if isinstance(raw_batch_scenes, (list, tuple)) and len(raw_batch_scenes) > 1:
                block_by_id = {str(b["block_id"]): b for b in blocks}
                scene_dicts = [
                    {**thaw(bs), "blocks": [block_by_id[str(bid)] for bid in bs.get("block_ids", ()) if str(bid) in block_by_id]}
                    for bs in raw_batch_scenes if isinstance(bs, Mapping)
                ]
                mid_s = len(scene_dicts) // 2
                child_specs = [
                    _build_candidate_scope_spec(
                        section_id=section_id, section_order=section_order, section_title=section_title,
                        scope_key=f"{scope.scope_key}.d{depth + 1}.{idx}",
                        scene_meta=_make_batch_scene_meta(section_id, half_scenes),
                        blocks_chunk=half_blocks, depth=depth + 1, revision=revision, route_id=route_id,
                        max_candidates=_batch_max_candidates(len(half_scenes), revision.settings.policy),
                        known_characters=known_characters, known_locations=known_locations,
                        known_entity_aliases=known_entity_aliases, glossary_terms_ru=glossary_terms_ru,
                        registry_sha256=scope.summary.get("registry_sha256"),
                    )
                    for idx, half_scenes in enumerate((scene_dicts[:mid_s], scene_dicts[mid_s:]))
                    if (half_blocks := [b for sm in half_scenes for b in sm["blocks"]])
                ]
                return child_specs or None
            if len(blocks) <= 1:
                return None
            mid = len(blocks) // 2
            scene_meta = {
                "scene_id": scope.summary.get("scene_id", ""),
                "scene_summary": req_input.get("scene_summary", ""),
                "location": req_input.get("location", ""),
                "participants": list(req_input.get("participants", ())),
                "scene_start_block_id": scope.summary.get("scene_start_block_id", ""),
                "scene_end_block_id": scope.summary.get("scene_end_block_id", ""),
            }
            return [
                _build_candidate_scope_spec(
                    section_id=section_id,
                    section_order=section_order,
                    section_title=section_title,
                    scope_key=f"{scope.scope_key}.d{depth + 1}.{idx}",
                    scene_meta=scene_meta,
                    blocks_chunk=half,
                    depth=depth + 1,
                    revision=revision,
                    route_id=route_id,
                    known_characters=known_characters,
                    known_locations=known_locations,
                    known_entity_aliases=known_entity_aliases,
                    glossary_terms_ru=glossary_terms_ru,
                    registry_sha256=scope.summary.get("registry_sha256"),
                )
                for idx, half in enumerate((blocks[:mid], blocks[mid:]))
            ]

        if scope.stage is IllustrationScopeStage.SELECTION:
            cards = [SelectedMomentCard.from_dict(c) for c in scope.summary.get("cards", ())]
            if len(cards) <= 2:
                return None
            mid = len(cards) // 2
            halves = [cards[:mid], cards[mid:]]
            # Both halves have size >= 2 if len(cards) >= 4; if len(cards) == 3, [2] and [1] -> carry singleton!
            round_num = int(scope.summary.get("round", 1))
            group_idx = int(scope.summary.get("group_idx", 0))
            max_per = int(
                scope.summary.get("effective_max_per_chapter", revision.settings.max_per_chapter)
            )
            prior_singletons = [
                SelectedMomentCard.from_dict(c)
                for c in scope.summary.get("carried_singletons", ())
            ]
            prior_shortlist = [
                SelectedMomentCard.from_dict(c)
                for c in scope.summary.get("prior_shortlist", ())
            ]
            prior_zeros = [str(z) for z in scope.summary.get("prior_zero_reasons", ())]
            raw_sel_gloss = req_input.get("glossary_terms_ru")
            sel_gloss = (
                {str(k): str(v) for k, v in raw_sel_gloss.items()}
                if isinstance(raw_sel_gloss, Mapping) and raw_sel_gloss
                else None
            )
            eval_halves = [h for h in halves if len(h) >= 2]
            extra_singletons = [h[0] for h in halves if len(h) == 1]
            if not eval_halves:
                return None
            return [
                _build_selection_scope_spec(
                    section_id=section_id,
                    section_order=section_order,
                    section_title=section_title,
                    scope_key=f"{scope.scope_key}.d{depth + 1}.{idx}",
                    round_num=round_num,
                    group_idx=group_idx,
                    cards=half,
                    group_cap=min(max_per, len(half) - 1),
                    depth=depth + 1,
                    revision=revision,
                    route_id=route_id,
                    chapter_cap=max_per,
                    carried_singletons=([*prior_singletons, *extra_singletons] if idx == 0 else ()),
                    prior_shortlist=(prior_shortlist if idx == 0 else ()),
                    prior_zero_reasons=(prior_zeros if idx == 0 else ()),
                    glossary_terms_ru=sel_gloss,
                    cand_set_sha=(
                        str(scope.summary["cand_set_sha"])
                        if scope.summary.get("cand_set_sha") is not None
                        else None
                    ),
                    selection_pass=int(scope.summary.get("selection_pass", 0)),
                )
                for idx, half in enumerate(eval_halves)
            ]
        return None

    def _abort_oversized_or_split(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope: IllustrationScope,
        attempt_id: str,
        revision: IllustrationSettingsRevision,
        is_composite: bool,
        depth: int,
        policy: IllustrationPolicy,
        reason_code: str,
    ) -> bool:
        notify = False
        with self._uow.transaction() as tx:
            tx.illustrations.release_reserved_call(attempt_id, reason_code=reason_code)
            if is_composite:
                if depth >= policy.max_split_depth:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=None,
                        reason_code=IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    )
                    self._mark_task_failed(
                        tx, task_id, IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value
                    )
                    return self._advance_after_candidates_failure(
                        tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id,
                        reason_code=IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    )
                children = self._split_children_for_scope(scope, revision, depth)
                if children:
                    try:
                        created = tx.illustrations.split_scope(
                            scope.id,
                            attempt_id=None,
                            children=children,
                            max_scopes=policy.max_scopes_per_generation,
                        )
                    except IllustrationLimitError as limit_err:
                        tx.illustrations.fail_scope(
                            scope.id, attempt_id=None, reason_code=limit_err.reason_code
                        )
                        self._mark_task_failed(tx, task_id, limit_err.reason_code)
                        return self._advance_after_candidates_failure(
                            tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id, reason_code=limit_err.reason_code
                        )
                    for child in created:
                        dispatch_scope_task(
                            tx,
                            child,
                            generation_id=generation_id,
                            task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                            id_factory=self._id_factory,
                            book_id=book_id,
                        )
                        notify = True
                    self._mark_task_succeeded(tx, task_id)
                    return notify

            tx.illustrations.fail_scope(scope.id, attempt_id=None, reason_code=reason_code)
            self._mark_task_failed(tx, task_id, reason_code)
            return self._advance_after_candidates_failure(
                tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id, reason_code=reason_code
            )

    def _handle_post_send_split(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope: IllustrationScope,
        attempt_id: str,
        revision: IllustrationSettingsRevision,
        depth: int,
        policy: IllustrationPolicy,
        fail_reason: str,
        detail: str | None = None,
    ) -> bool:
        notify = False
        with self._uow.transaction() as tx:
            head = tx.illustrations.get_head(book_id)
            gen = tx.illustrations.get_generation(book_id, generation_id)
            cur_rev = tx.illustrations.get_settings(book_id, revision.id)
            stale_reason: str | None = None
            if gen is None or gen.state is IllustrationGenerationState.REVOKED:
                stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
            elif head.active_generation_id != gen.id or head.settings_id != revision.id:
                stale_reason = IllustrationReasonCode.SETTINGS_CHANGED.value
            elif cur_rev is None or not cur_rev.settings.enabled:
                stale_reason = IllustrationReasonCode.CHANNEL_DISABLED.value
            elif cur_rev.settings.policy.policy_version != ILLUSTRATION_POLICY_VERSION:
                stop_unsupported_generation_in_tx(
                    tx, gen, policy_version=cur_rev.settings.policy.policy_version
                )
                stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
            else:
                cur_snap = self._source.snapshot(tx, book_id)
                if (
                    not cur_snap.compatible
                    or (cur_snap.source_sha256 is not None and cur_snap.source_sha256 != gen.source_sha256)
                    or (
                        gen.manifest_sha256 is not None
                        and cur_snap.manifest_sha256 != gen.manifest_sha256
                    )
                ):
                    stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value

            if stale_reason is not None:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": stale_reason},
                )
                if stale_reason == IllustrationReasonCode.SOURCE_CHANGED.value:
                    revoke_active_in_transaction(
                        tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                    )
                elif stale_reason != IllustrationReasonCode.STALE_ATTEMPT.value:
                    try:
                        tx.illustrations.fail_scope(
                            scope.id, attempt_id=None, reason_code=stale_reason
                        )
                    except IllustrationOwnershipError:
                        pass
                    finalize_generation_state_in_tx(
                        tx, book_id, generation_id, fallback_reason=stale_reason
                    )
                self._supersede_task(tx, task_id)
                return False

            if depth >= policy.max_split_depth:
                fail_outcome = (
                    {
                        "reason_code": IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                        "detail": compact_safe_detail(detail, max_bytes=256),
                    }
                    if detail and detail.strip()
                    else None
                )
                try:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=attempt_id,
                        reason_code=IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                        outcome=fail_outcome,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt_id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    return False
                self._mark_task_failed(
                    tx, task_id, IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value
                )
                return self._advance_after_candidates_failure(
                    tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id,
                    reason_code=IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                )
            children = self._split_children_for_scope(scope, revision, depth)
            if not children:
                fail_outcome = (
                    {
                        "reason_code": fail_reason,
                        "detail": compact_safe_detail(detail, max_bytes=256),
                    }
                    if detail and detail.strip()
                    else None
                )
                try:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=attempt_id,
                        reason_code=fail_reason,
                        outcome=fail_outcome,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt_id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    return False
                self._mark_task_failed(tx, task_id, fail_reason)
                return self._advance_after_candidates_failure(
                    tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id, reason_code=fail_reason
                )
            try:
                created = tx.illustrations.split_scope(
                    scope.id,
                    attempt_id=attempt_id,
                    children=children,
                    max_scopes=policy.max_scopes_per_generation,
                )
            except IllustrationOwnershipError:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                )
                return False
            except IllustrationLimitError as limit_err:
                try:
                    tx.illustrations.fail_scope(
                        scope.id, attempt_id=attempt_id, reason_code=limit_err.reason_code
                    )
                except IllustrationOwnershipError:
                    return False
                self._mark_task_failed(tx, task_id, limit_err.reason_code)
                return self._advance_after_candidates_failure(
                    tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id, reason_code=limit_err.reason_code
                )
            for child in created:
                dispatch_scope_task(
                    tx,
                    child,
                    generation_id=generation_id,
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    id_factory=self._id_factory,
                    book_id=book_id,
                )
                notify = True
            self._mark_task_succeeded(tx, task_id)
            return notify

    def _finalize_failure(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope_id: str,
        attempt_id: str,
        reason_code: str,
        detail: str | None = None,
    ) -> None:
        outcome = (
            {
                "reason_code": reason_code,
                "detail": compact_safe_detail(detail, max_bytes=256),
            }
            if detail and detail.strip()
            else None
        )
        with self._uow.transaction() as tx:
            try:
                tx.illustrations.fail_scope(
                    scope_id,
                    attempt_id=attempt_id,
                    reason_code=reason_code,
                    outcome=outcome,
                )
            except IllustrationOwnershipError:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                )
                return
            self._mark_task_failed(tx, task_id, reason_code)
            notify = self._advance_after_candidates_failure(
                tx, book_id=book_id, generation_id=generation_id, scope_id=scope_id, reason_code=reason_code
            )
        if notify and self._notify_work_available is not None:
            self._notify_work_available()

    def _advance_after_candidates_failure(
        self, tx: UnitOfWork, *, book_id: str, generation_id: str, scope_id: str, reason_code: str,
    ) -> bool:
        return advance_section_after_scope_failure(
            tx,
            book_id=book_id,
            generation_id=generation_id,
            scope_id=scope_id,
            stage=IllustrationScopeStage.CANDIDATES,
            reason_code=reason_code,
            source_snapshot_fn=self._source.snapshot,
            advance_fn=lambda t, g, r, sn, sid: self._advance_section(
                t, g, r, sn, sid, id_factory=self._id_factory
            ),
        )

    def _can_continue_activation(
        self,
        activation_calls_used: int,
        scope_id: str,
        book_id: str,
        policy: IllustrationPolicy,
    ) -> bool:
        if activation_calls_used >= policy.max_calls_per_scope_activation:
            return False
        with self._uow.transaction() as tx:
            scope = tx.illustrations.get_scope(scope_id)
            if scope is None:
                return False
            gen = tx.illustrations.get_generation(book_id, scope.generation_id)
            if gen is None:
                return False
            return (gen.calls_reserved + gen.calls_sent) < policy.max_calls_per_generation

    def _load_section_blocks(
        self,
        tx: UnitOfWork,
        book_id: str,
        section_id: str,
        snapshot: IllustrationSourceSnapshot,
    ) -> dict[str, tuple[int, int, DocumentBlock]]:
        document = tx.documents.get(book_id)
        if document is None:
            return {}
        order_by_sec = {e.section_id: e.order for e in snapshot.entries}
        sec = next((s for s in document.ordered_sections if s.id == section_id), None)
        if sec is None:
            return {}
        sec_order = order_by_sec.get(sec.id, sec.order)
        return {blk.id: (sec_order, idx, blk) for idx, blk in enumerate(textual_blocks(sec))}

    @staticmethod
    def _find_generation(tx: UnitOfWork, generation_id: str) -> IllustrationGeneration | None:
        for gen in tx.illustrations.list_active_generations():
            if gen.id == generation_id:
                return gen
        return None

    @staticmethod
    def _mark_task_succeeded(tx: UnitOfWork, task_id: str) -> None:
        task = tx.tasks.get(task_id)
        if task is None:
            return
        if task.status.value == "pending":
            task = task.start()
        if task.status.value == "running":
            tx.tasks.save(task.succeed())

    @staticmethod
    def _mark_task_failed(tx: UnitOfWork, task_id: str, reason_code: str) -> None:
        task = tx.tasks.get(task_id)
        if task is None:
            return
        if task.status.value == "pending":
            task = task.start()
        if task.status.value == "running":
            err_type = (
                ErrorType.CONFIGURATION
                if reason_code in {
                    IllustrationReasonCode.ROUTE_UNAVAILABLE.value,
                    IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    IllustrationReasonCode.SCOPE_LIMIT_EXHAUSTED.value,
                    IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
                }
                else ErrorType.MODEL_OUTPUT
                if reason_code in {
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                    IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                }
                else ErrorType.PERMANENT
            )
            tx.tasks.save(task.fail(TaskError(type=err_type, message=reason_code)))

    @staticmethod
    def _supersede_task(tx: UnitOfWork, task_id: str) -> None:
        task = tx.tasks.get(task_id)
        if task is not None and task.status.value in {"pending", "running", "failed"}:
            tx.tasks.save(task.supersede())

    @staticmethod
    def _abort_stale_running_scope(
        tx: UnitOfWork,
        scope: IllustrationScope,
        *,
        task_id: str,
        book_id: str,
        generation_id: str,
        reason_code: str,
    ) -> None:
        if scope.state is IllustrationScopeState.RUNNING:
            try:
                tx.illustrations.fail_scope(
                    scope.id, attempt_id=None, reason_code=reason_code
                )
            except IllustrationOwnershipError:
                pass
            finalize_generation_state_in_tx(
                tx, book_id, generation_id, fallback_reason=reason_code
            )
        IllustrationSelection._supersede_task(tx, task_id)

    @staticmethod
    def _refresh_generation_state(
        tx: UnitOfWork,
        book_id: str,
        generation_id: str,
        reason_code: str,
    ) -> None:
        finalize_generation_state_in_tx(
            tx, book_id, generation_id, fallback_reason=reason_code
        )


__all__ = [
    "IllustrationSelection",
    "SelectedAnchor",
    "SelectedMomentCard",
    "SelectedMoments",
    "deduplicate_candidates",
    "effective_chapter_illustration_cap",
    "effective_min_block_gap",
    "enforce_intra_chapter_diversity",
    "moments_conflict_diversity",
]
