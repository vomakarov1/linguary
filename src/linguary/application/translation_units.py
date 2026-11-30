"""Formation of `TranslationUnit`: grouping blocks sent to the model in a single call (PRD § 10, ALG-04).

A unit is a compute boundary rather than a storage unit: the model receives it whole for context,
but returns an individual result for each input block, and block results are persisted (ADR § 3).
The responsibility of this module is to determine unit boundaries.

Unit size is bounded primarily by source character count (`DEFAULT_MAX_UNIT_SOURCE_CHARS`,
configured via `LLMSettings.max_unit_source_chars`) and capped by block count
(`DEFAULT_MAX_UNIT_BLOCKS = 16`) so dialogue-heavy chapters do not collapse dozens of short turns
into a single fragile request. Processing exhibits a different cost profile than chapter analysis:
analysis returns a treatment mode and concise rationale, meaning roughly constant token consumption
per block regardless of length, whereas processing returns full translations proportional to
original length; hence `analysis_merge.DEFAULT_MAX_FRAGMENT_BLOCKS` does not apply here.

`PRESERVE_ONLY` and `DROP_WITH_WARNING` blocks do not enter units and do not fragment adjacent context:
they remain the concern of importer and exporter (PRD § 10.1).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

from linguary.application.context_builder import is_textual
from linguary.domain import (
    BlockTreatment,
    BlockType,
    DocumentBlock,
    InlineAnnotationType,
    TranslationUnit,
    TranslationUnitError,
    TreatmentPlan,
)
from linguary.domain.content_plan import Scene

#: Number of source characters sent in a single processing request. PRD § 10 targets
#: 2000-5000 source tokens; 8000 characters is ~2000 English tokens (~4 chars/token),
#: the lower bound of that target. Output fits within typical structured response limits:
#: a full Russian translation of that volume with vocabulary hints, language notes, and
#: JSON wrapping consumes ~5000-6000 tokens.
DEFAULT_MAX_UNIT_SOURCE_CHARS = 8000

#: Maximum number of blocks sent in a single processing request. Caps dialogue-heavy
#: chapters whose short lines would otherwise pack dozens of blocks into one unit.
DEFAULT_MAX_UNIT_BLOCKS = 16

#: Minimum fraction of the character or block budget filled before a scene boundary
#: may close the current unit early.
DEFAULT_SCENE_BOUNDARY_MIN_FILL = 0.4

#: Default weight of a `READ_AS_IS` block against the `max_blocks` cap.
DEFAULT_READ_AS_IS_BLOCK_WEIGHT = 1.0

#: Hard ceiling on physical blocks packed into a single unit when `READ_AS_IS` blocks
#: are weighted below 1.0 (unless `max_blocks` itself exceeds this value).
_MAX_WEIGHTED_PHYSICAL_BLOCKS = 60

#: Tolerance for floating-point comparisons to eliminate IEEE-754 summation drift.
_FLOAT_TOLERANCE = 1e-9

#: Block types occurring contiguously as a cohesive whole: list item, poem stanza, quote, table.
#: Splitting a list midway deprives the model of its start, while poetry loses its stanza context.
_COHESIVE_BLOCK_TYPES = frozenset(
    {BlockType.LIST_ITEM, BlockType.POEM, BlockType.QUOTE, BlockType.TABLE}
)

#: Maximum character length of a short list-like paragraph kept cohesive with adjacent list items.
_LIST_ITEM_MAX_CHARS = 120
_OPENING_DIALOGUE_QUOTES = frozenset({'“', '‘', '«', '„', '"', "'"})
_TERMINAL_SENTENCE_PUNCT = re.compile(r"(?:\.\.\.|…|[.!?])[\"'”’»)\]]*$")
_LEADING_LIST_NUMERAL = re.compile(r"^(?:\d{1,3}[.)]|\d{1,2})\s+\S")
_LEADING_LIST_DASH = re.compile(r"^(?:[-–—•·])\s+\S")
_INLINE_DIALOGUE_ATTRIBUTION = re.compile(r"[,!?….]\s*[—–]\s+[a-zа-яё]")
_ITALIC_ANNOTATION_TYPES = frozenset(
    {InlineAnnotationType.ITALIC, InlineAnnotationType.EMPHASIS}
)


def _validate_unit_ratio(value: float, *, message: str) -> float:
    """Validates a ratio/weight parameter strictly within (0.0, 1.0]."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
        or value > 1.0
    ):
        raise TranslationUnitError(message)
    return float(value)


def plan_translation_units(
    blocks: Iterable[DocumentBlock],
    plan: TreatmentPlan,
    *,
    id_factory: Callable[[], str],
    max_source_chars: int = DEFAULT_MAX_UNIT_SOURCE_CHARS,
    max_blocks: int | None = DEFAULT_MAX_UNIT_BLOCKS,
    scenes: Sequence[Scene] = (),
    scene_boundary_min_fill: float = DEFAULT_SCENE_BOUNDARY_MIN_FILL,
    read_as_is_block_weight: float = DEFAULT_READ_AS_IS_BLOCK_WEIGHT,
    full_weight_block_ids: Collection[str] = (),
) -> tuple[TranslationUnit, ...]:
    """Splits chapter blocks into groups for model calls (PRD § 10).

    Accepts chapter blocks in document order; non-textual blocks are filtered out
    (`context_builder.is_textual`), and treatments are retrieved from the saved plan.
    A textual block absent from the plan is not silently skipped: processing starts
    only after full chapter analysis, so an unlisted block raises `UnknownBlockError`.

    A chapter with no textual blocks (cover, illustration page) yields an empty result:
    nothing to process, no model calls.

    Scene endings may close a group once it fills `scene_boundary_min_fill` (default 40%)
    of the size or block limit. Cohesive runs stay intact and strict sizing takes
    precedence over this preference. `READ_AS_IS` blocks outside `full_weight_block_ids`
    consume `read_as_is_block_weight` toward `max_blocks`, bounded by a physical ceiling
    of `max(max_blocks, min(max_blocks * 2, 60))` blocks per unit.
    """
    if max_source_chars < 1:
        raise TranslationUnitError("предел размера группы блоков должен быть положительным")
    if max_blocks is not None and max_blocks < 1:
        raise TranslationUnitError("предел числа блоков в группе должен быть положительным")
    validated_min_fill = _validate_unit_ratio(
        scene_boundary_min_fill,
        message="порог заполнения группы на границе сцены должен быть в диапазоне (0, 1]",
    )
    validated_read_as_is_weight = _validate_unit_ratio(
        read_as_is_block_weight,
        message="вес блока READ_AS_IS должен быть в диапазоне (0, 1]",
    )
    ordered_pairs = tuple(
        (block, treatment)
        for block in blocks
        if is_textual(block) and (treatment := plan.treatment_for(block.id)).is_textual
    )
    if not ordered_pairs:
        return ()
    ordered = tuple(block for block, _ in ordered_pairs)
    full_weight_ids = frozenset(full_weight_block_ids)
    block_weights = {
        block.id: (
            validated_read_as_is_weight
            if treatment is BlockTreatment.READ_AS_IS and block.id not in full_weight_ids
            else 1.0
        )
        for block, treatment in ordered_pairs
    }
    max_physical_blocks = (
        None
        if max_blocks is None
        else (
            max(max_blocks, min(max_blocks * 2, _MAX_WEIGHTED_PHYSICAL_BLOCKS))
            if validated_read_as_is_weight < 1.0
            else max_blocks
        )
    )
    return tuple(
        TranslationUnit.of_blocks(id=id_factory(), blocks=group, plan=plan)
        for group in _grouped(
            ordered,
            max_source_chars=max_source_chars,
            max_blocks=max_blocks,
            max_physical_blocks=max_physical_blocks,
            scenes=scenes,
            scene_boundary_min_fill=validated_min_fill,
            block_weights=block_weights,
        )
    )


def _grouped(
    blocks: Sequence[DocumentBlock],
    *,
    max_source_chars: int,
    max_blocks: int | None = DEFAULT_MAX_UNIT_BLOCKS,
    max_physical_blocks: int | None = None,
    scenes: Sequence[Scene] = (),
    scene_boundary_min_fill: float = DEFAULT_SCENE_BOUNDARY_MIN_FILL,
    block_weights: Mapping[str, float] | None = None,
) -> tuple[tuple[DocumentBlock, ...], ...]:
    """Group boundaries: cohesive runs intact, sizing divided into balanced chapter portions.

    The chapter is not partitioned into maximal-size chunks, but into evenly sized portions
    based on both character and block count limits: a one-paragraph tail would cost an extra
    call without scene context. Limits remain strict — a portion never exceeds them, unless a
    single block exceeds the character limit: `DocumentBlock` is indivisible (ADR § 3).
    """
    weights = block_weights if block_weights is not None else {}
    effective_physical = (
        None
        if max_blocks is None
        else (max_blocks if max_physical_blocks is None else max_physical_blocks)
    )
    total = sum(len(block.text) for block in blocks)
    total_blocks = len(blocks)
    total_weight = math.fsum(weights.get(block.id, 1.0) for block in blocks)
    count_by_chars = max(1, -(-total // max_source_chars))
    if max_blocks is not None and effective_physical is not None:
        count_by_weight = max(
            1, math.ceil(max(0.0, total_weight - _FLOAT_TOLERANCE) / max_blocks)
        )
        count_by_physical = max(1, -(-total_blocks // effective_physical))
        count_by_blocks = max(count_by_weight, count_by_physical)
    else:
        count_by_weight = 1
        count_by_physical = 1
        count_by_blocks = 1
    count = max(count_by_chars, count_by_blocks)
    balance_by_blocks = count_by_blocks > count_by_chars
    balance_by_physical = count_by_physical > count_by_weight
    groups: list[list[DocumentBlock]] = []
    current: list[DocumentBlock] = []
    current_size = 0
    current_weight = 0.0
    placed = 0
    placed_blocks = 0
    placed_weight = 0.0
    scene_ends = {scene.end_block_id for scene in scenes}
    for cohesive in _cohesive_runs(
        blocks,
        max_source_chars=max_source_chars,
        max_blocks=max_blocks,
        max_physical_blocks=effective_physical,
        block_weights=weights,
    ):
        size = sum(len(block.text) for block in cohesive)
        run_blocks = len(cohesive)
        run_weight = math.fsum(weights.get(block.id, 1.0) for block in cohesive)
        current_blocks = len(current)
        if current and _closes_group(
            position=placed + current_size,
            size=size,
            current_size=current_size,
            position_blocks=placed_blocks + current_blocks,
            run_blocks=run_blocks,
            current_blocks=current_blocks,
            position_weight=placed_weight + current_weight,
            run_weight=run_weight,
            current_weight=current_weight,
            filled=len(groups),
            count=count,
            total=total,
            total_blocks=total_blocks,
            total_weight=total_weight,
            max_source_chars=max_source_chars,
            max_blocks=max_blocks,
            max_physical_blocks=effective_physical,
            balance_by_blocks=balance_by_blocks,
            balance_by_physical=balance_by_physical,
            scene_boundary=current[-1].id in scene_ends,
            scene_boundary_min_fill=scene_boundary_min_fill,
        ):
            groups.append(current)
            placed += current_size
            placed_blocks += current_blocks
            placed_weight += current_weight
            current, current_size, current_weight = [], 0, 0.0
        current.extend(cohesive)
        current_size += size
        current_weight += run_weight
    groups.append(current)
    return tuple(tuple(group) for group in groups)


def _closes_group(
    *,
    position: int,
    size: int,
    current_size: int,
    position_blocks: int,
    run_blocks: int,
    current_blocks: int,
    position_weight: float,
    run_weight: float,
    current_weight: float,
    filled: int,
    count: int,
    total: int,
    total_blocks: int,
    total_weight: float,
    max_source_chars: int,
    max_blocks: int | None,
    max_physical_blocks: int | None,
    balance_by_blocks: bool,
    balance_by_physical: bool,
    scene_boundary: bool = False,
    scene_boundary_min_fill: float = DEFAULT_SCENE_BOUNDARY_MIN_FILL,
) -> bool:
    """Whether the current group should close before the next cohesive run.

    The strict request limits precede a soft scene boundary at `scene_boundary_min_fill`.
    Otherwise, proximity to the balanced chapter partition boundary prevents a tiny tail:
    append a chunk while it brings the group closer to that boundary.
    """
    if current_size + size > max_source_chars:
        return True
    if max_blocks is not None and current_weight + run_weight > max_blocks + _FLOAT_TOLERANCE:
        return True
    if max_physical_blocks is not None and current_blocks + run_blocks > max_physical_blocks:
        return True
    if scene_boundary and (
        current_size + _FLOAT_TOLERANCE >= max_source_chars * scene_boundary_min_fill
        or (
            max_blocks is not None
            and current_weight + _FLOAT_TOLERANCE >= max_blocks * scene_boundary_min_fill
        )
        or (
            max_physical_blocks is not None
            and current_blocks + _FLOAT_TOLERANCE
            >= max_physical_blocks * scene_boundary_min_fill
        )
    ):
        return True
    if filled >= count - 1:
        return False
    if balance_by_blocks:
        if balance_by_physical:
            boundary = total_blocks * (filled + 1) / count
            return (
                abs(position_blocks + run_blocks - boundary)
                > abs(position_blocks - boundary) + _FLOAT_TOLERANCE
            )
        boundary = total_weight * (filled + 1) / count
        return (
            abs(position_weight + run_weight - boundary)
            > abs(position_weight - boundary) + _FLOAT_TOLERANCE
        )
    boundary = total * (filled + 1) / count
    return abs(position + size - boundary) > abs(position - boundary) + _FLOAT_TOLERANCE


def _cohesive_runs(
    blocks: Sequence[DocumentBlock],
    *,
    max_source_chars: int,
    max_blocks: int | None = DEFAULT_MAX_UNIT_BLOCKS,
    max_physical_blocks: int | None = None,
    block_weights: Mapping[str, float] | None = None,
) -> tuple[tuple[DocumentBlock, ...], ...]:
    """Chapter chunks that should not be split across requests (PRD § 10).

    Adjacent blocks sharing a parent container and contiguous blocks of lists, poetry,
    quotes, or tables are considered cohesive. Dialogue and logically linked paragraphs
    lack structural markers: block order within the group holds them together. A chunk
    exceeding the request limits on its own is broken into individual blocks: otherwise
    it would drag the group past the size or block limit.
    """
    runs: list[list[DocumentBlock]] = []
    for block in blocks:
        if runs and _is_cohesive_with(runs[-1][-1], block):
            runs[-1].append(block)
        else:
            runs.append([block])
    return tuple(
        run
        for group in runs
        for run in _split_oversized(
            group,
            max_source_chars=max_source_chars,
            max_blocks=max_blocks,
            max_physical_blocks=max_physical_blocks,
            block_weights=block_weights,
        )
    )


def _is_cohesive_with(previous: DocumentBlock, block: DocumentBlock) -> bool:
    """Whether adjacent blocks form a single cohesive unit."""
    if previous.parent_id is not None and previous.parent_id == block.parent_id:
        return True
    if previous.type is block.type and block.type in _COHESIVE_BLOCK_TYPES:
        return True
    if (
        previous.parent_id == block.parent_id
        and previous.type is BlockType.PARAGRAPH
        and block.type is BlockType.PARAGRAPH
    ):
        return _is_list_like_paragraph(previous) and _is_list_like_paragraph(block)
    return False


def _is_list_like_paragraph(block: DocumentBlock) -> bool:
    """Short homogeneous list-item paragraph (<= 120 chars, no terminal period or leading numeral/dash/italic)."""
    stripped = block.text.strip()
    if not stripped or len(stripped) > _LIST_ITEM_MAX_CHARS:
        return False
    if stripped[0] in _OPENING_DIALOGUE_QUOTES:
        return False
    if _LEADING_LIST_NUMERAL.match(stripped):
        return True
    if _LEADING_LIST_DASH.match(stripped):
        return not _INLINE_DIALOGUE_ATTRIBUTION.search(stripped)
    if _starts_with_italic(block):
        return True
    return not _TERMINAL_SENTENCE_PUNCT.search(stripped)


def _starts_with_italic(block: DocumentBlock) -> bool:
    """Whether inline italic/emphasis markup begins at the start of the paragraph text."""
    leading_ws = len(block.text) - len(block.text.lstrip())
    return any(
        annotation.type in _ITALIC_ANNOTATION_TYPES
        and annotation.start <= leading_ws < annotation.end
        for annotation in block.inline_annotations
    )


def _split_oversized(
    run: Sequence[DocumentBlock],
    *,
    max_source_chars: int,
    max_blocks: int | None = DEFAULT_MAX_UNIT_BLOCKS,
    max_physical_blocks: int | None = None,
    block_weights: Mapping[str, float] | None = None,
) -> tuple[tuple[DocumentBlock, ...], ...]:
    """Cohesive run as a whole or, if exceeding the limits, decomposed into individual blocks."""
    weights = block_weights if block_weights is not None else {}
    effective_physical = (
        None
        if max_blocks is None
        else (max_blocks if max_physical_blocks is None else max_physical_blocks)
    )
    run_weight = math.fsum(weights.get(block.id, 1.0) for block in run)
    if (
        sum(len(block.text) for block in run) <= max_source_chars
        and (max_blocks is None or run_weight <= max_blocks + _FLOAT_TOLERANCE)
        and (effective_physical is None or len(run) <= effective_physical)
    ):
        return (tuple(run),)
    return tuple((block,) for block in run)


__all__ = [
    "DEFAULT_MAX_UNIT_BLOCKS",
    "DEFAULT_MAX_UNIT_SOURCE_CHARS",
    "DEFAULT_READ_AS_IS_BLOCK_WEIGHT",
    "DEFAULT_SCENE_BOUNDARY_MIN_FILL",
    "plan_translation_units",
]
