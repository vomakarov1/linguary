"""Evidence boundaries and slot precedence for anchored illustration prompts."""

from linguary.domain.illustration_appearance import (
    CharacterCard,
    FormEvidence,
    VisualPart,
    resolve_character_appearance,
)


def test_atomic_clothing_part_is_removed_when_a_single_slot_changes() -> None:
    human = FormEvidence("human", "human", "adult", "01")
    face = VisualPart(("face",), "Round face", "design_assumption")
    outfit = VisualPart(("upper", "lower"), "Long dress", "source_fact", ("dress",))
    card = CharacterCard(human, (face, outfit))
    jacket = VisualPart(("upper",), "Short jacket", "source_fact", ("jacket",))
    facts = [("01", "human", outfit), ("02", "human", jacket)]

    before = resolve_character_appearance((human,), (card,), facts, event_position="01")
    after = resolve_character_appearance((human,), (card,), facts, event_position="02")

    assert before.parts == (face, outfit)
    assert before.form_key == "human"
    assert after.parts == (face, jacket)
    assert after.form_key == "human"
    assert after.visual_anchor_en == "Round face, Short jacket."


def test_new_age_or_ambiguous_form_does_not_inherit_the_earlier_card() -> None:
    child = FormEvidence("human", "human", "child", "01")
    adult = FormEvidence("human", "human", "adult", "02")
    reiterated = FormEvidence("human", "human", None, "03")
    animal = FormEvidence("cat", "nonhuman", None, "04")
    human = FormEvidence("human", "human", "adult", "04")
    card = CharacterCard(child, (VisualPart(("silhouette",), "Tiny frame", "design_assumption"),))
    old_fact = VisualPart(("hair",), "Short curls", "source_fact", ("curls",))
    new_fact = VisualPart(("mark",), "Shallow scar", "source_fact", ("scar",))
    facts = [("01", "human", old_fact), ("02", "human", new_fact)]

    aged = resolve_character_appearance((child, adult, reiterated), (card,), facts, event_position="03")
    ambiguous = resolve_character_appearance((child, adult, reiterated, animal, human), (card,), facts, event_position="04")

    assert aged.parts == (new_fact,)
    assert aged.form_key == "human"
    assert ambiguous.parts == ()
    assert ambiguous.form_key is None


def test_nonhuman_cat_form_uses_only_cat_card_and_reports_cat_form_key() -> None:
    cat = FormEvidence("d636907b71cd0248", "nonhuman", None, "01", form_class_en="tabby cat")
    human = FormEvidence("8692ca455d3bcfaf", "human", "adult", "02", form_class_en="woman")
    cat_part = VisualPart(("surface",), "Tabby fur with square markings", "source_fact", ("f-cat",))
    human_part = VisualPart(("hair",), "Tight dark bun", "source_fact", ("f-bun",))
    human_frame = VisualPart(("silhouette",), "Tall upright posture", "design_assumption", (), "Стройный силуэт")
    legacy_robe = VisualPart(("upper", "lower"), "Plain dark robe", "design_assumption", (), "Тёмная мантия")
    cat_card = CharacterCard(cat, (cat_part,))
    human_card = CharacterCard(human, (human_frame, human_part, legacy_robe))
    facts = [("01", cat.form_key, cat_part), ("02", human.form_key, human_part)]

    as_cat = resolve_character_appearance((cat, human), (cat_card, human_card), facts, event_position="01")
    as_human = resolve_character_appearance((cat, human), (cat_card, human_card), facts, event_position="02")

    assert as_cat.form_key == cat.form_key
    assert as_cat.form_label == "nonhuman: tabby cat"
    assert as_cat.parts == (cat_part,)
    assert "bun" not in as_cat.visual_anchor_en and "robe" not in as_cat.visual_anchor_en
    assert as_human.form_key == human.form_key
    assert as_human.form_label == "human: woman, adult"
    assert as_human.parts == (human_frame, human_part)
    assert "robe" not in as_human.visual_anchor_en


def test_untagged_facts_do_not_cross_form_change_boundaries() -> None:
    human_1 = FormEvidence("human", "human", "adult", "01", form_class_en="woman")
    cat = FormEvidence("cat", "nonhuman", None, "02", form_class_en="tabby cat")
    human_2 = FormEvidence("human", "human", "adult", "03", form_class_en="woman")

    pre_form_untagged = VisualPart(("mark",), "Unconfirmed early mark", "source_fact", ("f-early",))
    human_untagged_glasses = VisualPart(("accessory",), "Square spectacles", "source_fact", ("f-glasses",))
    cat_untagged = VisualPart(("surface",), "Dusty tabby paws", "source_fact", ("f-paws",))
    human_tagged = VisualPart(("hair",), "Tight dark bun", "source_fact", ("f-bun",))
    after_return_untagged = VisualPart(("face",), "Stern expression", "source_fact", ("f-stern",))
    facts = [
        ("00", None, pre_form_untagged),
        ("01", None, human_untagged_glasses),
        ("01", "human", human_tagged),
        ("025", None, cat_untagged),
        ("03", None, after_return_untagged),
    ]

    # Across human(adult) -> cat -> human(adult): untagged permanent human fact anchored under confirmed
    # human_1(adult) is preserved, while pre-confirmation (index < 0) and cat-era facts are blocked.
    returned = resolve_character_appearance((human_1, cat, human_2), (), facts, event_position="04")
    assert returned.parts == (human_tagged, after_return_untagged, human_untagged_glasses)

    # Across cat -> human: pre-cat and cat-era untagged facts do not leak into human form.
    pre_cat_untagged = VisualPart(("mark",), "Square markings", "source_fact", ("f-mark",))
    cat_to_human = resolve_character_appearance(
        (cat, human_2),
        (),
        [("00", None, pre_cat_untagged), ("02", None, cat_untagged), ("03", None, after_return_untagged)],
        event_position="03",
    )
    assert cat_to_human.parts == (after_return_untagged,)

    # Across human(age=None) -> infant -> child: untagged fact before the age shift does not leak.
    age_unknown = FormEvidence("human", "human", None, "01", form_class_en="human")
    infant = FormEvidence("human", "human", "infant", "02", form_class_en="baby")
    child = FormEvidence("human", "human", "child", "03", form_class_en="boy")
    swaddle = VisualPart(("upper", "lower"), "Wrapped in blankets", "source_fact", ("f-swaddle",))
    glasses = VisualPart(("accessory",), "Round taped glasses", "source_fact", ("f-glasses",))
    aged = resolve_character_appearance(
        (age_unknown, infant, child),
        (),
        [("01", None, swaddle), ("03", None, glasses)],
        event_position="03",
    )
    assert aged.parts == (glasses,)

    # Without any form change boundary, pre-confirmation untagged fact still applies to the first form.
    single_form = resolve_character_appearance(
        (human_2,), (), [("01", None, human_untagged_glasses)], event_position="03"
    )
    assert single_form.parts == (human_untagged_glasses,)


def test_accepted_card_projection_excludes_invented_basic_clothing_and_preserves_confirmed_parts() -> None:
    human = FormEvidence("human", "human", "child", "01", form_class_en="boy")
    hair = VisualPart(("hair",), "Untidy black hair", "source_fact", ("f-hair",))
    glasses = VisualPart(("accessory",), "Round taped glasses", "design_assumption", (), "Очки")
    face = VisualPart(("face",), "Thin face", "design_assumption", (), "Лицо")
    default_upper = VisualPart(("upper",), "Plain dark shirt", "design_assumption", (), "Верх")
    default_lower = VisualPart(("lower",), "Plain dark trousers", "design_assumption", (), "Низ")
    default_boots = VisualPart(("footwear",), "Worn dark boots", "design_assumption", (), "Обувь")
    card = CharacterCard(human, (hair, face, default_upper, default_lower, default_boots, glasses))

    # Even with NO local clothing fact, invented upper/lower/footwear design assumptions are excluded!
    base = resolve_character_appearance(
        (human,), (card,), [("01", "human", hair)], event_position="02"
    )
    assert base.parts == (hair, face, glasses)
    assert base.visual_anchor_en == "Untidy black hair, Thin face, Round taped glasses."

    # Confirmed source_fact clothing on the card (e.g. permanent uniform) IS strictly preserved,
    # while invented footwear on the same card stays excluded.
    uniform = VisualPart(("upper", "lower"), "Dark green uniform cloak", "source_fact", ("f-uni",))
    card_with_confirmed_cloth = CharacterCard(human, (hair, face, uniform, default_boots))
    with_confirmed = resolve_character_appearance(
        (human,),
        (card_with_confirmed_cloth,),
        [("01", "human", hair), ("01", "human", uniform)],
        event_position="02",
    )
    assert with_confirmed.parts == (hair, face, uniform)

    # Local source_fact clothing applies cleanly on top of empty clothing slots.
    school_robe = VisualPart(("upper",), "Black school cloak", "source_fact", ("f-robe",))
    with_upper = resolve_character_appearance(
        (human,), (card,), [("01", "human", hair), ("02", "human", school_robe)], event_position="02"
    )
    assert with_upper.parts == (hair, face, school_robe, glasses)

    wool_trousers = VisualPart(("lower",), "Heavy wool trousers", "source_fact", ("f-trousers",))
    with_lower = resolve_character_appearance(
        (human,), (card,), [("01", "human", hair), ("02", "human", wool_trousers)], event_position="02"
    )
    assert with_lower.parts == (hair, face, wool_trousers, glasses)


def test_state_change_clothing_resets_across_form_change_while_permanent_traits_survive() -> None:
    human_1 = FormEvidence("human", "human", "adult", "01", form_class_en="woman")
    cat = FormEvidence("cat", "nonhuman", None, "03", form_class_en="tabby cat")
    human_2 = FormEvidence("human", "human", "adult", "04", form_class_en="woman")
    scar = VisualPart(("mark",), "Thin silver scar", "source_fact", ("f-scar",), temporal_scope="permanent")
    robe = VisualPart(
        ("upper", "lower"), "Black school robe", "source_fact", ("f-robe",), temporal_scope="state_change",
    )
    cloak = VisualPart(
        ("upper",), "Heavy travelling cloak", "source_fact", ("f-cloak",), temporal_scope="state_change",
    )
    facts = [
        ("01", "human", scar),
        ("015", "human", robe),
        ("05", "human", cloak),
    ]

    # Same form across scenes (015 -> 02): confirmed state_change robe persists alongside permanent scar.
    in_robe = resolve_character_appearance((human_1,), (), facts, event_position="02")
    assert in_robe.parts == (robe, scar)

    # After human -> cat -> human form change (04): state_change robe resets, permanent scar survives!
    returned = resolve_character_appearance((human_1, cat, human_2), (), facts, event_position="04")
    assert returned.parts == (scar,)
    assert "Black school robe" not in returned.visual_anchor_en

    # New state_change clothing after returning to human (05) applies normally.
    new_cloak = resolve_character_appearance((human_1, cat, human_2), (), facts, event_position="05")
    assert new_cloak.parts == (cloak, scar)


def test_clear_suppresses_earlier_values_and_design_assumptions_without_emitting_text() -> None:
    human = FormEvidence("human", "human", "adult", "01", form_class_en="woman")
    face = VisualPart(("face",), "Sharp cheekbones", "design_assumption", (), "Лицо")
    card_hat = VisualPart(("headwear",), "Wide felt hat", "design_assumption", (), "Шляпа")
    card_scar = VisualPart(("mark",), "Jagged temple scar", "source_fact", ("f-scar",))
    card = CharacterCard(human, (face, card_hat, card_scar))

    set_hat = VisualPart(("headwear",), "Velvet hat", "source_fact", ("f-hat-1",))  # default operation="set"
    clear_hat = VisualPart(("headwear",), "No hat", "source_fact", ("f-hat-clear",), operation="clear")
    set_scar = VisualPart(("mark",), "Jagged temple scar", "source_fact", ("f-scar",))
    clear_scar = VisualPart(("mark",), "Scar hidden under hair", "source_fact", ("f-scar-clear",), operation="clear")
    restore_hat = VisualPart(("headwear",), "Simple wool cap", "source_fact", ("f-hat-2",), operation="set")

    cleared = resolve_character_appearance(
        (human,),
        (card,),
        [
            ("01", "human", set_hat),
            ("01", "human", set_scar),
            ("02", "human", clear_hat),
            ("02", "human", clear_scar),
        ],
        event_position="02",
    )
    assert cleared.parts == (face,)
    assert cleared.visual_anchor_en == "Sharp cheekbones."
    assert "No hat" not in cleared.visual_anchor_en
    assert "Wide felt hat" not in cleared.visual_anchor_en
    assert "Velvet hat" not in cleared.visual_anchor_en
    assert "Scar hidden" not in cleared.visual_anchor_en
    assert "Jagged temple scar" not in cleared.visual_anchor_en

    # Later set restores the cleared slot cleanly.
    restored = resolve_character_appearance(
        (human,),
        (card,),
        [
            ("01", "human", set_hat),
            ("02", "human", clear_hat),
            ("03", "human", restore_hat),
        ],
        event_position="03",
    )
    assert restored.parts == (face, restore_hat)
    assert restored.visual_anchor_en == "Sharp cheekbones, Simple wool cap."

    # Clearing the ONLY remaining slot yields an empty appearance (triggers unresolved/fallback upstream).
    only_hat_card = CharacterCard(human, (card_hat,))
    empty = resolve_character_appearance(
        (human,), (only_hat_card,), [("02", "human", clear_hat)], event_position="02"
    )
    assert empty.parts == ()
    assert empty.visual_anchor_en == ""


def test_clear_upper_preserves_independent_lower_and_keeps_composite_clothing_atomic() -> None:
    human = FormEvidence("human", "human", "adult", "01")
    face = VisualPart(("face",), "Calm eyes", "design_assumption")
    card = CharacterCard(human, (face,))

    # Independent upper + independent lower: clear upper preserves independent lower without emitting clear text.
    jacket = VisualPart(("upper",), "Wool jacket", "source_fact", ("f-jacket",))
    trousers = VisualPart(("lower",), "Dark wool trousers", "source_fact", ("f-trousers",))
    clear_upper = VisualPart(("upper",), "Took off jacket", "source_fact", ("f-clear-up",), operation="clear")
    kept_lower = resolve_character_appearance(
        (human,),
        (card,),
        [("01", "human", jacket), ("01", "human", trousers), ("02", "human", clear_upper)],
        event_position="02",
    )
    assert kept_lower.parts == (face, trousers)
    assert "Took off jacket" not in kept_lower.visual_anchor_en

    # Atomic composite ("upper", "lower"): clear upper suppresses the entire composite without splitting it.
    dress = VisualPart(("upper", "lower"), "Long black dress", "source_fact", ("f-dress",))
    cleared_composite = resolve_character_appearance(
        (human,),
        (card,),
        [("01", "human", dress), ("02", "human", clear_upper)],
        event_position="02",
    )
    assert cleared_composite.parts == (face,)
    assert "Long black dress" not in cleared_composite.visual_anchor_en

    # Composite + independent lower + clear upper: composite suppressed atomically, independent lower survives.
    skirt = VisualPart(("lower",), "Pleated wool skirt", "source_fact", ("f-skirt",))
    with_independent_lower = resolve_character_appearance(
        (human,),
        (card,),
        [("01", "human", dress), ("015", "human", skirt), ("02", "human", clear_upper)],
        event_position="02",
    )
    assert with_independent_lower.parts == (face, skirt)

    # Clear ("upper", "lower") followed by set lower still blocks an older pre-clear upper fact.
    clear_both = VisualPart(("upper", "lower"), "Removed outfit", "source_fact", ("f-clear-both",), operation="clear")
    partial_restore = resolve_character_appearance(
        (human,),
        (card,),
        [("01", "human", jacket), ("02", "human", clear_both), ("03", "human", trousers)],
        event_position="03",
    )
    assert partial_restore.parts == (face, trousers)
    assert "Wool jacket" not in partial_restore.visual_anchor_en

    # Later set upper restores upper alongside independent lower.
    coat = VisualPart(("upper",), "Short travelling coat", "source_fact", ("f-coat",))
    restored_upper = resolve_character_appearance(
        (human,),
        (card,),
        [("01", "human", jacket), ("01", "human", trousers), ("02", "human", clear_upper), ("03", "human", coat)],
        event_position="03",
    )
    assert restored_upper.parts == (face, coat, trousers)


def test_persistent_state_change_mark_and_silhouette_until_clear_or_form_change() -> None:
    human_1 = FormEvidence("human", "human", "adult", "01", form_class_en="man")
    cat = FormEvidence("cat", "nonhuman", None, "04", form_class_en="cat")
    human_2 = FormEvidence("human", "human", "adult", "05", form_class_en="man")

    perm_hair = VisualPart(("hair",), "Short black hair", "source_fact", ("f-hair",), temporal_scope="permanent")
    sc_mark = VisualPart(("mark",), "Fresh scar on temple", "source_fact", ("f-sc-mark",), temporal_scope="state_change")
    sc_sil = VisualPart(("silhouette",), "Stooped narrow frame", "source_fact", ("f-sc-sil",), temporal_scope="state_change")
    clear_mark = VisualPart(
        ("mark",), "Scar healed", "source_fact", ("f-clear-mark",), temporal_scope="state_change", operation="clear",
    )
    clear_sil = VisualPart(
        ("silhouette",), "Stoop gone", "source_fact", ("f-clear-sil",), temporal_scope="state_change", operation="clear",
    )
    facts = [
        ("01", "human", perm_hair),
        ("015", "human", sc_mark),
        ("015", "human", sc_sil),
        ("03", "human", clear_mark),
        ("03", "human", clear_sil),
    ]

    # Before clear (02): both persistent state_change mark and silhouette are active.
    active = resolve_character_appearance((human_1,), (), facts, event_position="02")
    assert active.parts == (sc_sil, perm_hair, sc_mark)

    # After confirmed clear (035): both cleared without emitting clear text; permanent hair remains.
    cleared = resolve_character_appearance((human_1,), (), facts, event_position="035")
    assert cleared.parts == (perm_hair,)
    assert "Scar healed" not in cleared.visual_anchor_en
    assert "Stoop gone" not in cleared.visual_anchor_en

    # Across form change human -> cat -> human (without clear): state_change mark and silhouette reset,
    # while permanent hair survives.
    no_clear_facts = [("01", "human", perm_hair), ("015", "human", sc_mark), ("015", "human", sc_sil)]
    after_form = resolve_character_appearance((human_1, cat, human_2), (), no_clear_facts, event_position="05")
    assert after_form.parts == (perm_hair,)
