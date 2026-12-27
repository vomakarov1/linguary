"""Building `TranslationUnit`s from chapter blocks and treatment plan (P3.T6, PRD § 10)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from analysis_fakes import sequential_ids
from processing_fakes import SECTION_ID, make_block, make_blocks, make_plan

from linguary.application.translation_units import (
    DEFAULT_MAX_UNIT_BLOCKS,
    DEFAULT_MAX_UNIT_SOURCE_CHARS,
    plan_translation_units,
)
from linguary.domain import (
    BlockTreatment,
    BlockType,
    DocumentBlock,
    InlineAnnotation,
    InlineAnnotationType,
    SupportStatus,
    TranslationUnit,
    TranslationUnitError,
    TreatmentPlan,
    UnknownBlockError,
)
from linguary.domain.content_plan import Scene


def plan_units(
    blocks: tuple[DocumentBlock, ...],
    *,
    plan: TreatmentPlan | None = None,
    max_source_chars: int = DEFAULT_MAX_UNIT_SOURCE_CHARS,
) -> tuple[TranslationUnit, ...]:
    """Block groups with predictable identifiers."""
    return plan_translation_units(
        blocks,
        plan if plan is not None else make_plan(blocks),
        id_factory=sequential_ids(),
        max_source_chars=max_source_chars,
    )


def sizes(units: tuple[TranslationUnit, ...]) -> tuple[int, ...]:
    """Source text character count for each group."""
    return tuple(sum(len(block.text) for block in unit.blocks) for unit in units)


def test_short_chapter_becomes_single_unit() -> None:
    """A chapter that fits within the size limit is sent to the model in a single request."""
    blocks = make_blocks(5)

    units = plan_units(blocks)

    assert len(units) == 1
    assert units[0].block_ids == tuple(block.id for block in blocks)
    assert units[0].section_id == SECTION_ID


def test_unit_keeps_treatment_from_plan() -> None:
    """Block treatment in the unit is taken from the stored plan rather than reassigned."""
    blocks = make_blocks(3)
    plan = make_plan(
        blocks,
        treatments=(
            BlockTreatment.TRANSLATE,
            BlockTreatment.GLOSSARY_ONLY,
            BlockTreatment.READ_AS_IS,
        ),
    )

    units = plan_units(blocks, plan=plan)

    assert tuple(item.treatment for item in units[0].items) == (
        BlockTreatment.TRANSLATE,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.READ_AS_IS,
    )


def test_long_chapter_splits_by_source_size() -> None:
    """A chapter longer than the limit is split into units, none of which exceed the limit."""
    blocks = make_blocks(10, text="a" * 100)

    units = plan_units(blocks, max_source_chars=250)

    assert sizes(units) == (200, 200, 200, 200, 200)
    assert sum(len(unit.items) for unit in units) == len(blocks)


def test_units_are_evenly_sized_instead_of_leaving_a_tail() -> None:
    """The chapter is split evenly rather than by max chunks: chunking would yield (400, 100)."""
    blocks = make_blocks(5, text="a" * 100)

    units = plan_units(blocks, max_source_chars=400)

    assert sizes(units) == (300, 200)


def test_unit_size_counts_characters_not_blocks() -> None:
    """The limit is measured by source text volume: a long paragraph goes alone, short ones together."""
    blocks = (
        make_block(order=0, text="a" * 200),
        make_block(order=1, text="b" * 20),
        make_block(order=2, text="c" * 20),
    )

    units = plan_units(blocks, max_source_chars=200)

    assert tuple(unit.block_ids for unit in units) == (
        (blocks[0].id,),
        (blocks[1].id, blocks[2].id),
    )


def test_block_longer_than_limit_becomes_its_own_unit() -> None:
    """A block longer than the limit is not split: it is sent to the model as its own unit."""
    blocks = (
        make_block(order=0, text="a" * 50),
        make_block(order=1, text="b" * 500),
        make_block(order=2, text="c" * 50),
    )

    units = plan_units(blocks, max_source_chars=100)

    assert tuple(unit.block_ids for unit in units) == (
        (blocks[0].id,),
        (blocks[1].id,),
        (blocks[2].id,),
    )


def test_list_items_stay_in_one_unit() -> None:
    """A list is not split across requests: otherwise the model would see it without context."""
    blocks = (
        make_block(order=0, text="a" * 50),
        *(
            make_block(order=index, text="b" * 30, type=BlockType.LIST_ITEM)
            for index in range(1, 4)
        ),
    )

    units = plan_units(blocks, max_source_chars=100)

    assert tuple(unit.block_ids for unit in units) == (
        (blocks[0].id,),
        tuple(block.id for block in blocks[1:]),
    )


def test_blocks_of_one_parent_stay_in_one_unit() -> None:
    """Blocks belonging to the same compound parent are not split across different requests."""
    parent = make_block(order=0, text="a" * 50)
    blocks = (
        parent,
        *(
            make_block(order=index, text="b" * 30, parent_id=parent.id)
            for index in range(1, 4)
        ),
    )

    units = plan_units(blocks, max_source_chars=100)

    assert tuple(unit.block_ids for unit in units) == (
        (parent.id,),
        tuple(block.id for block in blocks[1:]),
    )


def test_cohesive_run_longer_than_limit_splits_into_blocks() -> None:
    """A cohesive run longer than the limit is split into blocks rather than exceeding the limit."""
    blocks = tuple(
        make_block(order=index, text="b" * 80, type=BlockType.POEM) for index in range(4)
    )

    units = plan_units(blocks, max_source_chars=100)

    assert len(units) == 4
    assert max(sizes(units)) == 80


def test_non_textual_blocks_do_not_reach_the_model() -> None:
    """Images and preserved opaque constructs do not enter the unit (PRD § 10.1)."""
    blocks = (
        make_block(order=0),
        make_block(order=1, text="", type=BlockType.IMAGE),
        make_block(order=2, support_status=SupportStatus.PRESERVE_OPAQUE),
        make_block(order=3),
    )
    plan = make_plan((blocks[0], blocks[3]))

    units = plan_units(blocks, plan=plan)

    assert units[0].block_ids == (blocks[0].id, blocks[3].id)


def test_non_textual_treatment_is_skipped() -> None:
    """A block assigned a non-textual treatment by the plan is not sent to the model."""
    blocks = make_blocks(2)
    plan = TreatmentPlan.of_treatments(
        SECTION_ID,
        (
            (blocks[0].id, BlockTreatment.TRANSLATE),
            (blocks[1].id, BlockTreatment.PRESERVE_ONLY),
        ),
    )

    units = plan_units(blocks, plan=plan)

    assert units[0].block_ids == (blocks[0].id,)


def test_block_missing_from_plan_is_rejected() -> None:
    """A text block without a treatment in the plan is rejected: chapter analysis is incomplete."""
    blocks = make_blocks(2)
    plan = make_plan(blocks[:1])

    with pytest.raises(UnknownBlockError, match="отсутствует в плане"):
        plan_units(blocks, plan=plan)


def test_chapter_without_textual_blocks_gives_no_units() -> None:
    """A chapter with only an illustration produces no units for the model."""
    blocks = (make_block(order=0, text="", type=BlockType.IMAGE),)

    assert plan_units(blocks, plan=TreatmentPlan(section_id=SECTION_ID)) == ()


def test_non_positive_limit_is_rejected() -> None:
    """The unit size limit must be positive."""
    with pytest.raises(TranslationUnitError, match="положительным"):
        plan_units(make_blocks(1), max_source_chars=0)


def test_units_get_identifiers_from_factory() -> None:
    """Unit identifiers are issued by the caller factory, not the module itself."""
    blocks = make_blocks(4, text="a" * 100)

    units = plan_units(blocks, max_source_chars=200)

    assert tuple(unit.id for unit in units) == ("id-1", "id-2")


@pytest.mark.parametrize(
    ("block_chars", "scene_end", "expected_sizes"),
    ((400, 0, (400, 800, 400)), (399, 0, (798, 798)), (600, 3, (600, 600, 600, 600))),
)
def test_scene_boundaries_close_only_filled_groups_within_size_limit(
    block_chars: int, scene_end: int, expected_sizes: tuple[int, ...],
) -> None:
    blocks = make_blocks(4, text="a" * block_chars)
    scenes = (Scene("scene-1", 0, blocks[0].id, blocks[scene_end].id, "Opening"),)

    units = plan_translation_units(
        blocks, make_plan(blocks), id_factory=sequential_ids(),
        max_source_chars=1000, scenes=scenes,
    )

    assert sizes(units) == expected_sizes
    assert tuple(block for unit in units for block in unit.blocks) == blocks


def test_scene_boundary_does_not_split_cohesive_blocks() -> None:
    blocks = tuple(make_block(order=i, text="a" * 200, type=BlockType.POEM)
                   for i in range(4))
    units = plan_translation_units(
        blocks, make_plan(blocks), id_factory=sequential_ids(), max_source_chars=1000,
        scenes=(Scene("scene-1", 0, blocks[0].id, blocks[1].id, "Opening"),),
    )

    assert sizes(units) == (800,)


def test_no_split_group_references_in_source() -> None:
    """`src/` no longer names split paragraphs or fragment presentation."""
    root = Path(__file__).resolve().parents[3] / "src"
    markers = ("split_group", "linguary-paragraph-fragment")
    found = [
        f"{path.relative_to(root.parent)}:{number}: {line.strip()}"
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".gz"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if any(marker in line for marker in markers)
    ]

    assert found == []


def test_translation_units_keep_block_whole() -> None:
    """Blocks that share a split_group attribute are not glued into one unit."""
    leading = make_block(order=0, text="a" * 400)
    first = replace(
        make_block(order=1, text="b" * 400),
        attributes={"split_group": "/body/p[2]"},
    )
    second = replace(
        make_block(order=2, text="c" * 400),
        attributes={"split_group": "/body/p[2]"},
    )

    units = plan_units((leading, first, second), max_source_chars=1000)

    assert tuple(unit.block_ids for unit in units) == (
        (leading.id, first.id),
        (second.id,),
    )


def test_cohesive_runs_keep_homogeneous_book_list_in_single_unit() -> None:
    """Short homogeneous list-item paragraphs stay in one unit within max_source_chars without gluing narrative/dialogue."""
    lead = make_block(order=0, text="Hagrid handed Harry the parchment letter and watched him read it carefully. " * 2)
    book_list = (
        replace(
            make_block(order=1, text="The Standard Book of Spells (Grade 1) by Miranda Goshawk"),
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 37),),
        ),
        replace(
            make_block(order=2, text="A History of Magic by Bathilda Bagshot."),
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 18),),
        ),
        make_block(order=3, text="1. Three sets of plain work robes (black)"),
        make_block(order=4, text="2. One plain pointed hat (black) for day wear."),
        make_block(order=5, text="1 wand"),
        make_block(order=6, text="1 cauldron (pewter, standard size 2)"),
        make_block(order=7, text="Three sets of plain work robes (black)"),
        make_block(order=8, text="- 1 telescope"),
    )
    list_chars = sum(len(b.text) for b in book_list)
    assert all(len(b.text) <= 120 for b in book_list)
    assert len(lead.text) + list_chars > 380
    assert list_chars <= 380

    units = plan_units((lead, *book_list), max_source_chars=380)

    assert tuple(unit.block_ids for unit in units) == (
        (lead.id,),
        tuple(b.id for b in book_list),
    )

    # Oversized list run still respects max_source_chars by splitting into blocks.
    oversized_units = plan_units(book_list, max_source_chars=120)
    assert all(size <= 120 for size in sizes(oversized_units))
    assert len(oversized_units) > 1

    # Ordinary short narrative and dialogue paragraphs must NOT be glued into a cohesive run.
    prose = (
        make_block(order=0, text="Harry opened the letter quickly. " + "a" * 41 + "."),
        make_block(order=1, text="He looked up at Hagrid."),
        make_block(order=2, text="‘Where are we going?’"),
        make_block(order=3, text="‘Diagon Alley!’"),
        make_block(order=4, text="— Wait, — said Harry."),
        make_block(order=5, text="Hagrid smiled broadly."),
    )
    prose_units = plan_units(prose, max_source_chars=140)
    # Without list cohesion, the balanced boundary splits inside prose[1..5] instead of
    # deferring the entire 102-char tail into a separate unit.
    assert prose_units[0].block_ids == (prose[0].id, prose[1].id)
    assert prose_units[1].block_ids == (prose[2].id, prose[3].id, prose[4].id, prose[5].id)

    # Dialogue lines themselves (quotes and dash-attributed speech) are not glued either.
    dialogue_units = plan_units(prose[2:], max_source_chars=60)
    assert tuple(unit.block_ids for unit in dialogue_units) == (
        (prose[2].id, prose[3].id),
        (prose[4].id, prose[5].id),
    )


def test_default_max_blocks_splits_dialogue_heavy_chapter_into_balanced_units() -> None:
    """32 short dialogue blocks (< 8000 chars) split into 2 balanced units of 16 by default."""
    assert DEFAULT_MAX_UNIT_BLOCKS == 16
    blocks = make_blocks(32, text="a" * 99 + ".")

    units = plan_units(blocks)

    assert len(units) == 2
    assert tuple(len(unit.items) for unit in units) == (16, 16)
    assert tuple(b.id for unit in units for b in unit.blocks) == tuple(b.id for b in blocks)

    # 20 short blocks balance evenly (10 + 10) rather than leaving a 4-block tail.
    twenty = make_blocks(20, text="a" * 99 + ".")
    balanced = plan_units(twenty)
    assert tuple(len(unit.items) for unit in balanced) == (10, 10)


def test_max_blocks_none_disables_block_cap() -> None:
    """Passing max_blocks=None preserves unrestricted block count within max_source_chars."""
    blocks = make_blocks(32, text="a" * 99 + ".")

    units = plan_translation_units(
        blocks,
        make_plan(blocks),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=None,
    )

    assert len(units) == 1
    assert len(units[0].items) == 32


@pytest.mark.parametrize("bad_limit", [0, -1, -10])
def test_non_positive_max_blocks_is_rejected(bad_limit: int) -> None:
    """A non-positive max_blocks limit raises TranslationUnitError."""
    blocks = make_blocks(2)
    with pytest.raises(TranslationUnitError, match="положительным"):
        plan_translation_units(
            blocks,
            make_plan(blocks),
            id_factory=sequential_ids(),
            max_blocks=bad_limit,
        )


def test_cohesive_run_longer_than_max_blocks_splits_within_limit() -> None:
    """A cohesive list exceeding max_blocks decomposes into individual blocks and respects the cap."""
    blocks = tuple(
        make_block(order=i, text=f"Item {i:02d}", type=BlockType.LIST_ITEM) for i in range(20)
    )

    units = plan_units(blocks)

    assert len(units) == 2
    assert tuple(len(unit.items) for unit in units) == (10, 10)
    assert all(len(unit.items) <= DEFAULT_MAX_UNIT_BLOCKS for unit in units)


def test_scene_boundary_closes_group_at_40_percent_of_max_blocks() -> None:
    """A scene boundary closes a short-block group once 40% of max_blocks is filled."""
    blocks = make_blocks(12, text="a" * 49 + ".")

    # 6 blocks < 40% of 16 (6 * 5 = 30 < 32), so group does not close early.
    below_threshold = plan_translation_units(
        blocks,
        make_plan(blocks),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        scenes=(Scene("scene-1", 0, blocks[0].id, blocks[5].id, "Dialogue"),),
    )
    assert tuple(len(unit.items) for unit in below_threshold) == (12,)

    # 7 blocks >= 40% of 16 (7 * 5 = 35 >= 32), so group closes at scene boundary.
    at_threshold = plan_translation_units(
        blocks,
        make_plan(blocks),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        scenes=(Scene("scene-1", 0, blocks[0].id, blocks[6].id, "Dialogue"),),
    )
    assert tuple(len(unit.items) for unit in at_threshold) == (7, 5)


def test_custom_max_blocks_36_groups_short_blocks_and_scales_scene_boundary_threshold() -> None:
    """Explicit max_blocks=36 fits 36 short blocks and closes scene boundaries starting at 15 blocks."""
    thirty_six = make_blocks(36, text="a" * 49 + ".")
    single = plan_translation_units(
        thirty_six,
        make_plan(thirty_six),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
    )
    assert tuple(len(unit.items) for unit in single) == (36,)

    forty = make_blocks(40, text="a" * 49 + ".")
    balanced = plan_translation_units(
        forty,
        make_plan(forty),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
    )
    assert tuple(len(unit.items) for unit in balanced) == (20, 20)

    twenty = make_blocks(20, text="a" * 49 + ".")
    # 14 blocks < 40% of 36 (14 * 5 = 70 < 72), so scene boundary does not close early.
    below_threshold = plan_translation_units(
        twenty,
        make_plan(twenty),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        scenes=(Scene("scene-1", 0, twenty[0].id, twenty[13].id, "Dialogue"),),
    )
    assert tuple(len(unit.items) for unit in below_threshold) == (20,)

    # 15 blocks >= 40% of 36 (15 * 5 = 75 >= 72), so group closes at scene boundary.
    at_threshold = plan_translation_units(
        twenty,
        make_plan(twenty),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        scenes=(Scene("scene-1", 0, twenty[0].id, twenty[14].id, "Dialogue"),),
    )
    assert tuple(len(unit.items) for unit in at_threshold) == (15, 5)
