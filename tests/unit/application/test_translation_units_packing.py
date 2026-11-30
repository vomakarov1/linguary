"""Weighted packing, scene-boundary fill, and physical block ceiling for `plan_translation_units`."""

from __future__ import annotations

import math

import pytest
from analysis_fakes import sequential_ids
from processing_fakes import make_block, make_blocks, make_plan

from linguary.application.translation_units import (
    DEFAULT_MAX_UNIT_BLOCKS,
    DEFAULT_MAX_UNIT_SOURCE_CHARS,
    DEFAULT_READ_AS_IS_BLOCK_WEIGHT,
    DEFAULT_SCENE_BOUNDARY_MIN_FILL,
    plan_translation_units,
)
from linguary.domain import BlockTreatment, BlockType, TranslationUnit, TranslationUnitError
from linguary.domain.content_plan import Scene


def _sizes(units: tuple[TranslationUnit, ...]) -> tuple[int, ...]:
    return tuple(sum(len(block.text) for block in unit.blocks) for unit in units)


def _block_counts(units: tuple[TranslationUnit, ...]) -> tuple[int, ...]:
    return tuple(len(unit.items) for unit in units)


def test_default_packing_parameters_preserve_exact_legacy_partitioning() -> None:
    """Explicit defaults match omitted arguments and preserve byte-for-byte legacy partitioning."""
    assert DEFAULT_SCENE_BOUNDARY_MIN_FILL == 0.4
    assert DEFAULT_READ_AS_IS_BLOCK_WEIGHT == 1.0

    blocks = make_blocks(32, text="a" * 49 + ".")
    treatments = tuple(
        BlockTreatment.READ_AS_IS if i % 2 == 0 else BlockTreatment.TRANSLATE
        for i in range(len(blocks))
    )
    plan = make_plan(blocks, treatments=treatments)
    scenes = (
        Scene("scene-1", 0, blocks[0].id, blocks[6].id, "Opening"),
        Scene("scene-2", 1, blocks[7].id, blocks[19].id, "Middle"),
        Scene("scene-3", 2, blocks[20].id, blocks[31].id, "Ending"),
    )

    legacy = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=DEFAULT_MAX_UNIT_BLOCKS,
        scenes=scenes,
    )
    explicit = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=DEFAULT_MAX_UNIT_BLOCKS,
        scenes=scenes,
        scene_boundary_min_fill=DEFAULT_SCENE_BOUNDARY_MIN_FILL,
        read_as_is_block_weight=DEFAULT_READ_AS_IS_BLOCK_WEIGHT,
        full_weight_block_ids=(),
    )

    assert tuple(u.block_ids for u in explicit) == tuple(u.block_ids for u in legacy)
    # 7 blocks >= 40% of 16 -> closes at scene-1; next 13 blocks >= 40% -> closes at scene-2.
    assert _block_counts(explicit) == (7, 13, 12)


def test_scene_boundary_min_fill_controls_char_and_block_closing_threshold() -> None:
    """scene_boundary_min_fill=0.6 does not close at 50% fill, but closes at >= 60% fill."""
    # Character fill threshold: 500 chars (50%) does not close; 650 chars (65%) closes.
    char_blocks_50 = (
        make_block(order=0, text="a" * 500),
        make_block(order=1, text="b" * 300),
    )
    units_50 = plan_translation_units(
        char_blocks_50,
        make_plan(char_blocks_50),
        id_factory=sequential_ids(),
        max_source_chars=1000,
        max_blocks=16,
        scenes=(Scene("s1", 0, char_blocks_50[0].id, char_blocks_50[0].id, "S1"),),
        scene_boundary_min_fill=0.6,
    )
    assert _sizes(units_50) == (800,)

    char_blocks_65 = (
        make_block(order=0, text="a" * 650),
        make_block(order=1, text="b" * 300),
    )
    units_65 = plan_translation_units(
        char_blocks_65,
        make_plan(char_blocks_65),
        id_factory=sequential_ids(),
        max_source_chars=1000,
        max_blocks=16,
        scenes=(Scene("s1", 0, char_blocks_65[0].id, char_blocks_65[0].id, "S1"),),
        scene_boundary_min_fill=0.6,
    )
    assert _sizes(units_65) == (650, 300)

    # Block fill threshold: max_blocks=20 -> 10 blocks (50%) stays open; 13 blocks (65%) closes.
    blocks = make_blocks(16, text="a" * 49 + ".")
    plan = make_plan(blocks)
    units_block_50 = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=20,
        scenes=(Scene("s1", 0, blocks[0].id, blocks[9].id, "S1"),),
        scene_boundary_min_fill=0.6,
    )
    assert _block_counts(units_block_50) == (16,)

    units_block_65 = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=20,
        scenes=(Scene("s1", 0, blocks[0].id, blocks[12].id, "S1"),),
        scene_boundary_min_fill=0.6,
    )
    assert _block_counts(units_block_65) == (13, 3)

    # Exact float boundary with IEEE-754 product > exact integer (100 * 0.14 == 14.000000000000002).
    assert 100 * 0.14 > 14.0
    exact_blocks = (
        make_block(order=0, text="a" * 13 + "."),
        make_block(order=1, text="b" * 9 + "."),
    )
    units_exact = plan_translation_units(
        exact_blocks,
        make_plan(exact_blocks),
        id_factory=sequential_ids(),
        max_source_chars=100,
        max_blocks=16,
        scenes=(Scene("s1", 0, exact_blocks[0].id, exact_blocks[0].id, "S1"),),
        scene_boundary_min_fill=0.14,
    )
    assert _sizes(units_exact) == (14, 10)


def test_read_as_is_block_weight_packs_read_as_is_while_translate_and_glossary_keep_full_weight() -> (
    None
):
    """READ_AS_IS blocks consume read_as_is_block_weight, while TRANSLATE and GLOSSARY_ONLY consume 1.0."""
    read_blocks = make_blocks(32, text="a" * 49 + ".")
    read_plan = make_plan(read_blocks, treatments=(BlockTreatment.READ_AS_IS,) * 32)
    packed = plan_translation_units(
        read_blocks,
        read_plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(packed) == (32,)

    # TRANSLATE and GLOSSARY_ONLY stay at weight 1.0 even when read_as_is_block_weight < 1.0.
    for treatment in (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY):
        heavy_blocks = make_blocks(17, text="a" * 49 + ".")
        heavy_plan = make_plan(heavy_blocks, treatments=(treatment,) * 17)
        heavy_units = plan_translation_units(
            heavy_blocks,
            heavy_plan,
            id_factory=sequential_ids(),
            max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
            max_blocks=16,
            read_as_is_block_weight=0.5,
        )
        assert _block_counts(heavy_units) == (9, 8)

    # Mixed unit: 8 TRANSLATE (weight 8) + 16 READ_AS_IS (weight 8) = weight 16 -> 1 unit.
    mixed_blocks = make_blocks(24, text="a" * 49 + ".")
    mixed_plan = make_plan(
        mixed_blocks,
        treatments=(BlockTreatment.TRANSLATE,) * 8 + (BlockTreatment.READ_AS_IS,) * 16,
    )
    mixed_units = plan_translation_units(
        mixed_blocks,
        mixed_plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(mixed_units) == (24,)


def test_full_weight_block_ids_forces_read_as_is_blocks_to_weight_one() -> None:
    """Blocks listed in full_weight_block_ids (e.g. english_help difficulties) always cost 1.0."""
    blocks = make_blocks(24, text="a" * 49 + ".")
    plan = make_plan(blocks, treatments=(BlockTreatment.READ_AS_IS,) * 24)

    # Without full_weight_block_ids: 24 * 0.5 = 12.0 <= 16 -> 1 unit.
    unprotected = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(unprotected) == (24,)

    # With 10 READ_AS_IS blocks marked full-weight: 10 * 1.0 + 14 * 0.5 = 17.0 > 16 -> 2 units.
    full_ids = [block.id for block in blocks[:10]] + ["nonexistent-block-id"]
    protected = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        read_as_is_block_weight=0.5,
        full_weight_block_ids=full_ids,
    )
    assert len(protected) == 2
    full_id_set = frozenset(full_ids)
    for unit in protected:
        unit_weight = sum(1.0 if block.id in full_id_set else 0.5 for block in unit.blocks)
        assert unit_weight <= 16.0 + 1e-9
    assert tuple(b.id for u in protected for b in u.blocks) == tuple(b.id for b in blocks)


def test_physical_block_ceiling_caps_packing_and_balances_count_by_physical() -> None:
    """max_physical_blocks = max(max_blocks, min(max_blocks * 2, 60)) is enforced on unit size and count."""
    # max_blocks=36, weight=0.5 -> max_physical_blocks=60.
    sixty = make_blocks(60, text="a" * 29 + ".")
    sixty_units = plan_translation_units(
        sixty,
        make_plan(sixty, treatments=(BlockTreatment.READ_AS_IS,) * 60),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(sixty_units) == (60,)

    # 61 READ_AS_IS blocks have weight 30.5 <= 36, but exceed physical ceiling 60 -> 2 balanced units.
    sixty_one = make_blocks(61, text="a" * 29 + ".")
    sixty_one_units = plan_translation_units(
        sixty_one,
        make_plan(sixty_one, treatments=(BlockTreatment.READ_AS_IS,) * 61),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(sixty_one_units) == (31, 30)

    # Low weight with mixed blocks: count_by_physical (2) > count_by_weight (1) must balance cleanly.
    ninety = make_blocks(90, text="a" * 29 + ".")
    ninety_plan = make_plan(
        ninety,
        treatments=(BlockTreatment.TRANSLATE,) * 10 + (BlockTreatment.READ_AS_IS,) * 80,
    )
    ninety_units = plan_translation_units(
        ninety,
        ninety_plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        read_as_is_block_weight=0.1,
    )
    assert _block_counts(ninety_units) == (45, 45)
    assert all(len(unit.items) <= 60 for unit in ninety_units)


def test_physical_block_ceiling_and_weight_enforced_in_split_oversized() -> None:
    """Cohesive runs split when exceeding max_physical_blocks OR weighted max_blocks."""
    # 65 cohesive LIST_ITEM READ_AS_IS blocks: weight=13.0 <= 36, but 65 > physical cap 60 -> splits.
    oversized_physical = tuple(
        make_block(order=i, text=f"Item {i:02d}", type=BlockType.LIST_ITEM) for i in range(65)
    )
    units_physical = plan_translation_units(
        oversized_physical,
        make_plan(oversized_physical, treatments=(BlockTreatment.READ_AS_IS,) * 65),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        read_as_is_block_weight=0.2,
    )
    assert len(units_physical) == 2
    assert all(len(unit.items) <= 60 for unit in units_physical)

    # 20 cohesive LIST_ITEM READ_AS_IS blocks with max_blocks=16, weight=0.5 -> stays whole (weight 10, physical 20 <= 32).
    fitting_run = tuple(
        make_block(order=i, text=f"Item {i:02d}", type=BlockType.LIST_ITEM) for i in range(20)
    )
    units_fitting = plan_translation_units(
        fitting_run,
        make_plan(fitting_run, treatments=(BlockTreatment.READ_AS_IS,) * 20),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(units_fitting) == (20,)

    # Same 20 cohesive blocks, but 14 are in full_weight_block_ids -> weight 17.0 > 16 -> splits!
    units_weighted_split = plan_translation_units(
        fitting_run,
        make_plan(fitting_run, treatments=(BlockTreatment.READ_AS_IS,) * 20),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=16,
        read_as_is_block_weight=0.5,
        full_weight_block_ids=tuple(block.id for block in fitting_run[:14]),
    )
    assert len(units_weighted_split) == 2


def test_physical_block_ceiling_handles_large_max_blocks_and_none() -> None:
    """max_blocks=80 is not reduced below 80, and max_blocks=None keeps block count uncapped."""
    eighty = make_blocks(80, text="a" * 29 + ".")
    units_80 = plan_translation_units(
        eighty,
        make_plan(eighty, treatments=(BlockTreatment.READ_AS_IS,) * 80),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=80,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(units_80) == (80,)

    eighty_one = make_blocks(81, text="a" * 29 + ".")
    units_81 = plan_translation_units(
        eighty_one,
        make_plan(eighty_one, treatments=(BlockTreatment.READ_AS_IS,) * 81),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=80,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(units_81) == (41, 40)

    seventy_five = make_blocks(75, text="a" * 29 + ".")
    units_none = plan_translation_units(
        seventy_five,
        make_plan(seventy_five, treatments=(BlockTreatment.READ_AS_IS,) * 75),
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=None,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(units_none) == (75,)


def test_max_source_chars_counts_full_character_length_of_read_as_is_blocks() -> None:
    """READ_AS_IS weighting never discounts character length against max_source_chars."""
    blocks = make_blocks(10, text="a" * 199 + ".")
    plan = make_plan(blocks, treatments=(BlockTreatment.READ_AS_IS,) * 10)

    units = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=1000,
        max_blocks=36,
        read_as_is_block_weight=0.5,
    )

    assert _sizes(units) == (1000, 1000)
    assert _block_counts(units) == (5, 5)


def test_float_tolerance_prevents_ieee754_drift_splits() -> None:
    """Iterative float sums slightly above an exact integer limit do not spuriously split units."""
    # In IEEE-754, summing 0.7 ten times yields 7.000000000000001 > 7.
    drifted = 0.0
    for _ in range(10):
        drifted += 0.7
    assert drifted > 7.0

    blocks = make_blocks(10, text="a" * 29 + ".")
    plan = make_plan(blocks, treatments=(BlockTreatment.READ_AS_IS,) * 10)

    units = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=7,
        read_as_is_block_weight=0.7,
    )

    assert _block_counts(units) == (10,)


def test_scene_boundary_closes_on_physical_ceiling_fill() -> None:
    """When physical block cap is tighter than weighted cap, scene boundaries honor physical fill too."""
    # max_blocks=36, weight=0.5 -> max_physical_blocks=60, 60% of 60 = 36 blocks.
    blocks = make_blocks(44, text="a" * 29 + ".")
    plan = make_plan(blocks, treatments=(BlockTreatment.READ_AS_IS,) * 44)

    # 30 blocks (50% of 60, weight 15.0 < 21.6) stays open.
    below = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        scenes=(Scene("s1", 0, blocks[0].id, blocks[29].id, "S1"),),
        scene_boundary_min_fill=0.6,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(below) == (44,)

    # 36 blocks (60% of physical ceiling 60) closes at scene boundary.
    at_physical_fill = plan_translation_units(
        blocks,
        plan,
        id_factory=sequential_ids(),
        max_source_chars=DEFAULT_MAX_UNIT_SOURCE_CHARS,
        max_blocks=36,
        scenes=(Scene("s1", 0, blocks[0].id, blocks[35].id, "S1"),),
        scene_boundary_min_fill=0.6,
        read_as_is_block_weight=0.5,
    )
    assert _block_counts(at_physical_fill) == (36, 8)


@pytest.mark.parametrize(
    "bad_value",
    [0.0, -0.1, 1.01, math.nan, math.inf, -math.inf, True, False],
)
def test_invalid_scene_boundary_min_fill_raises_translation_unit_error(bad_value: float) -> None:
    """scene_boundary_min_fill outside (0, 1], non-finite, or bool raises TranslationUnitError."""
    blocks = make_blocks(2)
    with pytest.raises(TranslationUnitError):
        plan_translation_units(
            blocks,
            make_plan(blocks),
            id_factory=sequential_ids(),
            scene_boundary_min_fill=bad_value,
        )


@pytest.mark.parametrize(
    "bad_value",
    [0.0, -0.5, 1.1, math.nan, math.inf, -math.inf, True, False],
)
def test_invalid_read_as_is_block_weight_raises_translation_unit_error(bad_value: float) -> None:
    """read_as_is_block_weight outside (0, 1], non-finite, or bool raises TranslationUnitError."""
    blocks = make_blocks(2)
    with pytest.raises(TranslationUnitError):
        plan_translation_units(
            blocks,
            make_plan(blocks),
            id_factory=sequential_ids(),
            read_as_is_block_weight=bad_value,
        )
