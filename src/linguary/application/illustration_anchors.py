"""Source spans and occurrence keys for the character-anchor policy."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

from linguary.application.context_builder import _analysis_visible_origins
from linguary.application.illustration_context import (
    QuoteResolutionResult,
    _all_occurrences,
    _normalized_occurrences,
    resolve_quote_anchor,
)
from linguary.application.illustration_dto import TextEvidenceDTO
from linguary.domain.content_plan import SourceAnchor, canonical_sha
from linguary.domain.document import DocumentBlock
from linguary.domain.illustrations import format_position_key


def resolve_text_evidence(
    block: DocumentBlock, evidence: TextEvidenceDTO, *, section_order: int, block_order: int,
) -> QuoteResolutionResult:
    outer = resolve_quote_anchor(
        block, evidence.quote, section_order=section_order, block_order=block_order,
    )
    if outer.anchor is None:
        return outer

    visible, origins = _analysis_visible_origins(block)
    left = bisect_left(origins, outer.anchor.start)
    right = bisect_left(origins, outer.anchor.end)
    quoted = visible[left:right]
    excerpt = evidence.evidence_text
    if not excerpt.strip():
        return QuoteResolutionResult(status="missing")
    matches = [(start, start + len(excerpt)) for start in _all_occurrences(quoted, excerpt)]
    if not matches:
        matches = _normalized_occurrences(quoted, excerpt)
    index = evidence.evidence_occurrence - 1
    if not 0 <= index < len(matches):
        return QuoteResolutionResult(status="missing")
    start, end = matches[index]
    start, end = origins[left + start], origins[left + end - 1] + 1
    return QuoteResolutionResult(
        status="resolved",
        anchor=SourceAnchor(block_id=block.id, start=start, end=end, quote=block.text[start:end]),
        position_key=format_position_key(section_order, block_order, start),
        known_at_position_key=format_position_key(section_order, block_order, end),
    )


def occurrence_key(anchor: SourceAnchor, entity_kind: str) -> str:
    return canonical_sha((anchor.block_id, anchor.start, anchor.end, entity_kind))


def canonical_occurrences(members: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep maximal spans from one identity cluster, with an ordered sweep per block."""
    ordered = sorted(
        members, key=lambda member: (member["block_id"], member["char_start"], -member["char_end"]),
    )
    occurrences: list[dict[str, Any]] = []
    for member in ordered:
        if occurrences:
            outer = occurrences[-1]
            if outer["block_id"] == member["block_id"] and member["char_end"] <= outer["char_end"]:
                continue
        occurrences.append({
            key: member[key] for key in ("occurrence_key", "block_id", "char_start", "char_end")
        })
    return occurrences
