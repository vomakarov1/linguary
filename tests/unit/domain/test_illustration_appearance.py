"""Evidence boundaries and slot precedence for anchored illustration prompts."""

from linguary.domain.illustration_appearance import (
    CharacterCard,
    FormEvidence,
    ResolvedAppearance,
    VisualPart,
    resolve_character_appearance,
)


def test_visual_anchor_trims_each_part_and_keeps_terminal_punctuation() -> None:
    parts = (
        VisualPart(("hair",), "  Untidy hair. ", "design_assumption"),
        VisualPart(("face",), " .;, ", "design_assumption"),
        VisualPart(("mark",), " Faint freckles;, ", "design_assumption"),
        VisualPart(("footwear",), " Sturdy boots! ", "design_assumption"),
    )

    assert ResolvedAppearance(parts).visual_anchor_en == "Untidy hair, Faint freckles, Sturdy boots!"
    assert ResolvedAppearance(parts[1:2]).visual_anchor_en == ""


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


def test_mr9b_age_change_chain_preserves_new_era_card_across_unspecified_age_and_mixed_keys() -> None:
    from linguary.domain.illustration_appearance import LEGACY_HUMAN_FORM_KEY, build_form_key

    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "boy", "child")
    assert fk_infant != fk_child != LEGACY_HUMAN_FORM_KEY

    infant_frame = VisualPart(("silhouette",), "Compact infant frame", "design_assumption", (), "Силуэт младенца")
    child_frame = VisualPart(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт мальчика")
    swaddle = VisualPart(("upper", "lower"), "Wrapped in blankets", "source_fact", ("f-swaddle",), temporal_scope="permanent")
    glasses = VisualPart(("accessory",), "Round taped glasses", "source_fact", ("f-glasses",), temporal_scope="permanent")
    early_child_hair = VisualPart(("hair",), "Untidy black hair", "source_fact", ("f-hair",), temporal_scope="permanent")

    # Case 1: New MR-9B keys — infant (01) -> child with 0 facts (02) -> age unspecified with base key (03).
    forms_new = (
        FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(fk_child, "human", "child", "02", form_class_en="boy"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="boy"),
    )
    cards_new = (
        CharacterCard(FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), (infant_frame,)),
        CharacterCard(FormEvidence(fk_child, "human", "child", "02", form_class_en="boy"), (child_frame,)),
    )
    facts_new = [
        ("01", fk_infant, swaddle),
        # Same-sentence permanent fact preceding child form proof still binds via explicit child era key.
        ("019", fk_child, early_child_hair),
        ("03", LEGACY_HUMAN_FORM_KEY, glasses),
    ]
    ch1 = resolve_character_appearance(forms_new, cards_new, facts_new, event_position="01")
    ch2 = resolve_character_appearance(forms_new, cards_new, facts_new, event_position="02")
    ch3 = resolve_character_appearance(forms_new, cards_new, facts_new, event_position="03")
    assert ch1.parts == (infant_frame, swaddle) and ch1.form_key == fk_infant
    assert ch2.parts == (child_frame, early_child_hair) and ch2.form_key == fk_child
    assert "Wrapped in blankets" not in ch2.visual_anchor_en
    assert ch3.parts == (child_frame, early_child_hair, glasses) and ch3.form_key == fk_child
    assert ch3.form_label == "human: boy, child"
    assert "Compact infant frame" not in ch3.visual_anchor_en

    # Case 2: Saved pre-MR9B forms all sharing LEGACY_HUMAN_FORM_KEY with distinct age-era cards & zero Ch.2 facts.
    forms_legacy = (
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", "child", "02", form_class_en="boy"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="boy"),
    )
    facts_legacy = [("01", LEGACY_HUMAN_FORM_KEY, swaddle), ("03", LEGACY_HUMAN_FORM_KEY, glasses)]
    ch2_leg = resolve_character_appearance(forms_legacy, cards_new, facts_legacy, event_position="02")
    ch3_leg = resolve_character_appearance(forms_legacy, cards_new, facts_legacy, event_position="03")
    assert ch2_leg.parts == (child_frame,) and ch2_leg.form_key == fk_child
    assert ch3_leg.parts == (child_frame, glasses) and ch3_leg.form_key == fk_child


def test_mr9b_time_jump_with_unknown_age_blocks_old_infant_card_and_preserves_shapeshift() -> None:
    from linguary.domain.illustration_appearance import (
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        build_form_key,
    )

    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "boy", "child")
    fk_adult = build_form_key("human", "woman", "adult")
    fk_cat = build_form_key("nonhuman", "tabby cat", None)
    fk_shadow = build_form_key(None, "shadowy figure", None)

    infant_frame = VisualPart(("silhouette",), "Compact infant frame", "design_assumption", (), "Младенец")
    child_frame = VisualPart(("silhouette",), "Slender boy frame", "design_assumption", (), "Мальчик")
    adult_frame = VisualPart(("silhouette",), "Tall upright posture", "design_assumption", (), "Женщина")
    adult_hair = VisualPart(("hair",), "Tight dark bun", "source_fact", ("f-bun",), temporal_scope="permanent")
    swaddle = VisualPart(("upper", "lower"), "Wrapped in blankets", "source_fact", ("f-swaddle",), temporal_scope="permanent")
    post_jump_cloak = VisualPart(("upper",), "Dark travelling cloak", "source_fact", ("f-cloak",), temporal_scope="permanent")

    infant_card = CharacterCard(FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), (infant_frame,))
    child_card = CharacterCard(FormEvidence(fk_child, "human", "child", "04", form_class_en="boy"), (child_frame,))
    adult_card = CharacterCard(FormEvidence(fk_adult, "human", "adult", "01", form_class_en="woman"), (adult_frame,))

    # 1. infant (01) -> confirmed time jump (02, TIME_JUMP_FORM_KEY) -> age unspecified human (03)
    forms_jump = (
        FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="person"),
    )
    # Without post-jump facts -> empty (blocks old infant card & infant blankets!).
    no_facts_after_jump = resolve_character_appearance(
        forms_jump, (infant_card,), [("01", fk_infant, swaddle)], event_position="03",
    )
    assert no_facts_after_jump.parts == ()
    assert "Compact infant frame" not in no_facts_after_jump.visual_anchor_en
    assert "Wrapped in blankets" not in no_facts_after_jump.visual_anchor_en

    # Single post-jump mention with untagged fact (form_key=None at 025) resolves BOTH at 025 AND in Ch.3 (03)!
    on_barrier = resolve_character_appearance(
        forms_jump, (infant_card,),
        [("01", fk_infant, swaddle), ("025", None, post_jump_cloak)],
        event_position="025",
    )
    assert on_barrier.parts == (post_jump_cloak,)
    after_barrier_untagged = resolve_character_appearance(
        forms_jump, (infant_card,),
        [("01", fk_infant, swaddle), ("025", None, post_jump_cloak)],
        event_position="03",
    )
    assert after_barrier_untagged.parts == (post_jump_cloak,)
    assert after_barrier_untagged.form_label == "human: person"

    # Also with fact tagged LEGACY_HUMAN_FORM_KEY after barrier -> ONLY post-jump fact renders!
    with_fact_after_jump = resolve_character_appearance(
        forms_jump, (infant_card,),
        [("01", fk_infant, swaddle), ("025", LEGACY_HUMAN_FORM_KEY, post_jump_cloak)],
        event_position="03",
    )
    assert with_fact_after_jump.parts == (post_jump_cloak,)

    # Subsequent explicit child (04) -> age unspecified (05) establishes child card cleanly.
    forms_later_child = (
        *forms_jump,
        FormEvidence(fk_child, "human", "child", "04", form_class_en="boy"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "05", form_class_en="boy"),
    )
    later_child = resolve_character_appearance(
        forms_later_child, (infant_card, child_card), [("01", fk_infant, swaddle)], event_position="05",
    )
    assert later_child.parts == (child_frame,) and later_child.form_key == fk_child

    # 2. Nonhuman shape-shift (human adult -> cat -> human age_band=None) keeps adult card.
    shapeshift_forms = (
        FormEvidence(fk_adult, "human", "adult", "01", form_class_en="woman"),
        FormEvidence(fk_cat, "nonhuman", None, "02", form_class_en="tabby cat"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="woman"),
    )
    returned = resolve_character_appearance(shapeshift_forms, (adult_card,), [("01", fk_adult, adult_hair)], event_position="03")
    assert returned.parts == (adult_frame, adult_hair) and returned.form_key == fk_adult

    # 3. Non-jump regression guard: ordinary family=None ("shadowy figure") OR same-position ambiguity
    #    MUST NOT set a time-jump barrier or wipe out earlier adult card & permanent facts!
    shadow_forms = (
        FormEvidence(fk_adult, "human", "adult", "01", form_class_en="woman"),
        FormEvidence(fk_shadow, None, None, "02", form_class_en="shadowy figure"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="woman"),
    )
    after_shadow = resolve_character_appearance(shadow_forms, (adult_card,), [("01", fk_adult, adult_hair)], event_position="03")
    assert after_shadow.parts == (adult_frame, adult_hair) and after_shadow.form_key == fk_adult

    ambiguous_forms = (
        FormEvidence(fk_adult, "human", "adult", "01", form_class_en="woman"),
        FormEvidence(fk_cat, "nonhuman", None, "02", form_class_en="tabby cat"),
        FormEvidence(fk_adult, "human", "adult", "02", form_class_en="woman"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="woman"),
    )
    after_ambiguous = resolve_character_appearance(ambiguous_forms, (adult_card,), [("01", fk_adult, adult_hair)], event_position="03")
    assert after_ambiguous.parts == (adult_frame, adult_hair) and after_ambiguous.form_key == fk_adult

    # 4. Deferred age reveal (None -> adult) across a shapeshift keeps the initial ageless human card & permanent facts!
    ageless_card = CharacterCard(FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "01", form_class_en="woman"), (adult_frame,))
    deferred_shapeshift = (
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "01", form_class_en="woman"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", "adult", "02", form_class_en="woman"),
        FormEvidence(fk_cat, "nonhuman", None, "03", form_class_en="tabby cat"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "04", form_class_en="woman"),
    )
    after_deferred = resolve_character_appearance(
        deferred_shapeshift, (ageless_card,), [("01", LEGACY_HUMAN_FORM_KEY, adult_hair)], event_position="04",
    )
    assert after_deferred.parts == (adult_frame, adult_hair) and after_deferred.form_key == LEGACY_HUMAN_FORM_KEY
    assert after_deferred.form_label == "human: woman, adult"


def test_mr9b_separate_hair_and_beard_facts_preserve_both_while_clear_and_updates_work() -> None:
    from linguary.domain.illustration_appearance import build_form_key

    fk_adult = build_form_key("human", "man", "adult")
    man = FormEvidence(fk_adult, "human", "adult", "01", form_class_en="man")
    hair_1 = VisualPart(("hair",), "Long silver hair", "source_fact", ("f-hair-1",), temporal_scope="permanent")
    beard_1 = VisualPart(("hair",), "Long silver beard", "source_fact", ("f-beard-1",), temporal_scope="permanent")
    hair_2 = VisualPart(("hair",), "Trimmed white hair", "source_fact", ("f-hair-2",), temporal_scope="state_change")
    beard_2 = VisualPart(("hair",), "Short grey beard", "source_fact", ("f-beard-2",), temporal_scope="state_change")
    clear_hair = VisualPart(("hair",), "No hair", "source_fact", ("f-clear",), temporal_scope="state_change", operation="clear")
    glasses = VisualPart(("accessory",), "Half-moon spectacles", "source_fact", ("f-glasses",), temporal_scope="permanent")

    # Separate hair + beard facts in the single "hair" slot preserve BOTH in deterministic head->facial order!
    both = resolve_character_appearance(
        (man,), (), [("01", fk_adult, hair_1), ("02", fk_adult, beard_1), ("01", fk_adult, glasses)], event_position="02",
    )
    assert both.parts == (hair_1, beard_1, glasses)
    assert both.visual_anchor_en == "Long silver hair, Long silver beard, Half-moon spectacles."

    # Tricky hair/facial-hair phrasing cases preserve both without misclassifying facial hair or braided beards.
    for head_desc, facial_desc in (
        ("Long silver plaits", "Thick facial hair"),
        ("Dark dreadlocks", "Long grey beard in two braids"),
        ("Short dark pigtails", "Mustached"),
        ("Neat dark braid", "Moustached with mutton chops"),
    ):
        hp = VisualPart(("hair",), head_desc, "source_fact", ("fh",), temporal_scope="permanent")
        fp = VisualPart(("hair",), facial_desc, "source_fact", ("ff",), temporal_scope="permanent")
        res = resolve_character_appearance((man,), (), [("01", fk_adult, hp), ("02", fk_adult, fp)], event_position="02")
        assert res.parts == (hp, fp), (head_desc, facial_desc, res.parts)

    # Updating head hair replaces only head hair while preserving beard; updating beard replaces only beard.
    updated_head = resolve_character_appearance(
        (man,), (), [("01", fk_adult, beard_1), ("01", fk_adult, hair_1), ("03", fk_adult, hair_2)], event_position="03",
    )
    assert updated_head.parts == (hair_2, beard_1)
    updated_beard = resolve_character_appearance(
        (man,), (), [("01", fk_adult, hair_1), ("01", fk_adult, beard_1), ("03", fk_adult, beard_2)], event_position="03",
    )
    assert updated_beard.parts == (hair_1, beard_2)

    # Confirmed clear on "hair" clears BOTH head hair and beard without emitting clear text, and blocks pre-clear beard.
    cleared_then_hair = resolve_character_appearance(
        (man,), (),
        [("01", fk_adult, hair_1), ("01", fk_adult, beard_1), ("02", fk_adult, clear_hair), ("03", fk_adult, hair_2)],
        event_position="03",
    )
    assert cleared_then_hair.parts == (hair_2,)
    assert "beard" not in cleared_then_hair.visual_anchor_en and "No hair" not in cleared_then_hair.visual_anchor_en


def test_mr1_rules_versions_and_indelible_permanent_traits_cross_age_and_jump_barriers() -> None:
    from linguary.domain.illustration_appearance import (
        APPEARANCE_RULES_VERSION,
        FORM_KEY_RULES_VERSION,
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        build_form_key,
    )

    assert APPEARANCE_RULES_VERSION == 8
    assert FORM_KEY_RULES_VERSION == 2

    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "boy", "child")
    fk_adult = build_form_key("human", "woman", "adult")
    fk_cat = build_form_key("nonhuman", "tabby cat", None)

    child_frame = VisualPart(("silhouette",), "Slender boy frame", "design_assumption", (), "Силуэт")
    child_invented_hair = VisualPart(("hair",), "Muted brown hair", "design_assumption", (), "Волосы")
    child_invented_face = VisualPart(("face",), "Plain boyish face", "design_assumption", (), "Лицо")
    child_card = CharacterCard(
        FormEvidence(fk_child, "human", "child", "03", form_class_en="boy"),
        (child_frame, child_invented_hair, child_invented_face),
    )

    scar = VisualPart(("mark",), "Lightning-shaped scar on forehead", "source_fact", ("f-scar",), temporal_scope="permanent")
    black_hair = VisualPart(("hair",), "Tuft of jet-black hair", "source_fact", ("f-hair",), temporal_scope="permanent")
    green_eyes = VisualPart(("face",), "Bright green eyes", "source_fact", ("f-eyes",), temporal_scope="permanent")
    swaddle = VisualPart(("upper", "lower"), "Wrapped in blankets", "source_fact", ("f-swaddle",), temporal_scope="permanent")
    baby_pigtails = VisualPart(("hair",), "Blonde pigtails", "source_fact", ("f-pigtails",), temporal_scope="permanent")
    baby_curls = VisualPart(("hair",), "Short curls", "source_fact", ("f-curls",), temporal_scope="permanent")
    baby_long_hair = VisualPart(("hair",), "Long golden hair", "source_fact", ("f-long-gold",), temporal_scope="permanent")
    baby_sil = VisualPart(("silhouette",), "Tiny infant body", "source_fact", ("f-sil",), temporal_scope="permanent")
    baby_acc = VisualPart(("accessory",), "Silver rattle", "source_fact", ("f-acc",), temporal_scope="permanent")
    baby_hat = VisualPart(("headwear",), "Knitted bonnet", "source_fact", ("f-hat",), temporal_scope="permanent")
    baby_surf = VisualPart(("surface",), "Rosy infant skin", "source_fact", ("f-surf",), temporal_scope="permanent")
    sc_mark = VisualPart(("mark",), "Fresh bruise on temple", "source_fact", ("f-sc-mark",), temporal_scope="state_change")
    ep_mark = VisualPart(("mark",), "Smudge of soot", "source_fact", ("f-ep-mark",), temporal_scope="episodic")

    # 1. Across time_jump + age_barrier + infant != child + different form_key:
    #    scar and jet-black hair transfer and suppress invented "Muted brown hair", while clothing,
    #    infant hairstyles, silhouette, accessory, headwear, surface, and non-permanent marks stay blocked.
    forms_harry = (
        FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump"),
        FormEvidence(fk_child, "human", "child", "03", form_class_en="boy"),
    )
    ch1_facts = [
        ("01", fk_infant, swaddle),
        ("01", fk_infant, baby_sil),
        ("01", fk_infant, baby_acc),
        ("01", fk_infant, baby_hat),
        ("01", fk_infant, baby_surf),
        ("01", fk_infant, black_hair),
        ("01", fk_infant, scar),
        ("015", fk_infant, baby_pigtails),
        ("016", fk_infant, baby_curls),
        ("0165", fk_infant, baby_long_hair),
        ("017", fk_infant, sc_mark),
        ("018", fk_infant, ep_mark),
    ]
    before_block_17 = resolve_character_appearance(forms_harry, (child_card,), ch1_facts, event_position="03")
    assert before_block_17.form_key == fk_child
    assert before_block_17.form_label == "human: boy, child"
    assert before_block_17.parts == (child_frame, black_hair, child_invented_face, scar)
    assert "Muted brown hair" not in before_block_17.visual_anchor_en
    assert "Wrapped in blankets" not in before_block_17.visual_anchor_en
    assert "pigtails" not in before_block_17.visual_anchor_en
    assert "Long golden hair" not in before_block_17.visual_anchor_en
    assert "bruise" not in before_block_17.visual_anchor_en

    # Infant hair with explicit length ("Long golden hair") alone does NOT cross time_jump.
    long_hair_only = resolve_character_appearance(
        forms_harry, (child_card,), [("01", fk_infant, baby_long_hair)], event_position="03",
    )
    assert long_hair_only.parts == (child_frame, child_invented_hair, child_invented_face)
    assert "Long golden hair" not in long_hair_only.visual_anchor_en

    # Eye color transfers across age_barrier alone (without jump_barrier) and suppresses invented face assumption.
    direct_age_forms = (
        FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(fk_child, "human", "child", "03", form_class_en="boy"),
    )
    with_eyes = resolve_character_appearance(
        direct_age_forms,
        (child_card,),
        [("01", fk_infant, black_hair), ("01", fk_infant, green_eyes), ("01", fk_infant, scar)],
        event_position="03",
    )
    assert with_eyes.parts == (child_frame, black_hair, green_eyes, scar)
    assert "Plain boyish face" not in with_eyes.visual_anchor_en

    # Across jump_barrier with unknown post-jump age (no child card yet): scar + black hair still transfer.
    jump_unknown_age = (
        FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump"),
        FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="person"),
    )
    res_unknown_age = resolve_character_appearance(
        jump_unknown_age, (), [("01", fk_infant, swaddle), ("01", fk_infant, black_hair), ("01", fk_infant, scar)],
        event_position="03",
    )
    assert res_unknown_age.parts == (black_hair, scar)

    # Clear or replacement in the new era stops the pre-barrier trait.
    clear_scar = VisualPart(("mark",), "No scar", "source_fact", ("f-clear-scar",), temporal_scope="state_change", operation="clear")
    dyed_hair = VisualPart(("hair",), "Silver hair", "source_fact", ("f-silver",), temporal_scope="permanent")
    overridden = resolve_character_appearance(
        forms_harry,
        (child_card,),
        [("01", fk_infant, black_hair), ("01", fk_infant, scar), ("03", fk_child, clear_scar), ("03", fk_child, dyed_hair)],
        event_position="03",
    )
    assert overridden.parts == (child_frame, dyed_hair, child_invented_face)

    # 2. Nonhuman -> human: feline permanent mark, eyes, and fur NEVER leak into human form!
    cat_mark = VisualPart(("mark",), "Square markings around eyes", "source_fact", ("f-cat-mark",), temporal_scope="permanent")
    cat_eyes = VisualPart(("face",), "Green eyes", "source_fact", ("f-cat-eyes",), temporal_scope="permanent")
    cat_fur = VisualPart(("hair",), "Black fur", "source_fact", ("f-cat-fur",), temporal_scope="permanent")
    human_bun = VisualPart(("hair",), "Tight dark bun", "source_fact", ("f-bun",), temporal_scope="permanent")
    cat_to_human = resolve_character_appearance(
        (
            FormEvidence(fk_cat, "nonhuman", None, "01", form_class_en="tabby cat"),
            FormEvidence(fk_adult, "human", "adult", "02", form_class_en="woman"),
        ),
        (),
        [
            ("00", None, cat_mark),
            ("01", fk_cat, cat_mark),
            ("01", None, cat_eyes),
            ("01", fk_cat, cat_fur),
            ("02", fk_adult, human_bun),
        ],
        event_position="02",
    )
    assert cat_to_human.parts == (human_bun,)

    # Same-sentence human-era fact preceding the first infant form proof still transfers cleanly.
    same_sentence_infant = resolve_character_appearance(
        forms_harry,
        (child_card,),
        [("005", fk_infant, scar), ("005", fk_infant, black_hair)],
        event_position="03",
    )
    assert same_sentence_infant.parts == (child_frame, black_hair, child_invented_face, scar)

    # 3. Pre-barrier clear on mark/hair/face (both state_change and permanent) blocks older indelible traits
    #    from resurrecting after time_jump/age_barrier WITHOUT suppressing new-era card design_assumptions,
    #    while a later pre-barrier set after clear still transfers cleanly.
    clear_mark_sc = VisualPart(("mark",), "No scar", "source_fact", ("f-cm-sc",), temporal_scope="state_change", operation="clear")
    clear_hair_perm = VisualPart(("hair",), "No hair", "source_fact", ("f-ch-p",), temporal_scope="permanent", operation="clear")
    clear_hair_sc = VisualPart(("hair",), "No hair", "source_fact", ("f-ch-sc",), temporal_scope="state_change", operation="clear")
    clear_face_sc = VisualPart(("face",), "No eyes", "source_fact", ("f-cf-sc",), temporal_scope="state_change", operation="clear")
    new_scar = VisualPart(("mark",), "Faint chin scar", "source_fact", ("f-scar-2",), temporal_scope="permanent")

    pre_cleared_jump = resolve_character_appearance(
        forms_harry,
        (child_card,),
        [
            ("01", fk_infant, scar),
            ("01", fk_infant, black_hair),
            ("01", fk_infant, green_eyes),
            ("015", fk_infant, clear_mark_sc),
            ("015", fk_infant, clear_hair_perm),
            ("015", fk_infant, clear_face_sc),
        ],
        event_position="03",
    )
    assert pre_cleared_jump.parts == (child_frame, child_invented_hair, child_invented_face)

    pre_cleared_hair_sc = resolve_character_appearance(
        direct_age_forms,
        (child_card,),
        [("01", fk_infant, black_hair), ("015", fk_infant, clear_hair_sc)],
        event_position="03",
    )
    assert pre_cleared_hair_sc.parts == (child_frame, child_invented_hair, child_invented_face)

    set_after_pre_clear = resolve_character_appearance(
        forms_harry,
        (child_card,),
        [("01", fk_infant, scar), ("015", fk_infant, clear_mark_sc), ("018", fk_infant, new_scar)],
        event_position="03",
    )
    assert set_after_pre_clear.parts == (child_frame, child_invented_hair, child_invented_face, new_scar)

    # Nonhuman clear never blocks an earlier human scar across eras.
    human_cat_child = (
        FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"),
        FormEvidence(fk_cat, "nonhuman", None, "015", form_class_en="tabby cat"),
        FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump"),
        FormEvidence(fk_child, "human", "child", "03", form_class_en="boy"),
    )
    cat_clear_ignored = resolve_character_appearance(
        human_cat_child,
        (child_card,),
        [("01", fk_infant, scar), ("015", fk_cat, clear_mark_sc)],
        event_position="03",
    )
    assert cat_clear_ignored.parts == (child_frame, child_invented_hair, child_invented_face, scar)

    # Human -> cat (currently nonhuman): human permanent mark/hair NEVER leak into cat form.
    human_to_cat = resolve_character_appearance(
        (
            FormEvidence(fk_adult, "human", "adult", "01", form_class_en="woman"),
            FormEvidence(fk_cat, "nonhuman", None, "02", form_class_en="tabby cat"),
        ),
        (),
        [("01", fk_adult, scar), ("01", fk_adult, black_hair), ("02", fk_cat, cat_mark)],
        event_position="02",
    )
    assert human_to_cat.parts == (cat_mark,)


def test_mr1_permanent_slot_facets_merge_non_conflicting_details_and_preserve_state_change_override() -> None:
    from linguary.domain.illustration_appearance import build_form_key

    fk_child = build_form_key("human", "boy", "child")
    boy = FormEvidence(fk_child, "human", "child", "01", form_class_en="boy")

    # Card stores source_fact parts without temporal_scope (mirrors DESIGN registry loading).
    card_hair = VisualPart(("hair",), "Black hair", "source_fact", ("f-hair",))
    card_face = VisualPart(("face",), "Thin face", "source_fact", ("f-face",))
    card_build = VisualPart(("silhouette",), "Small and skinny", "source_fact", ("f-build",))
    card = CharacterCard(boy, (card_build, card_hair, card_face))

    f_build = VisualPart(("silhouette",), "Small and skinny", "source_fact", ("f-build",), temporal_scope="permanent")
    f_knees = VisualPart(("silhouette",), "Knobbly knees", "source_fact", ("f-knees",), temporal_scope="permanent")
    f_hair = VisualPart(("hair",), "Black hair", "source_fact", ("f-hair",), temporal_scope="permanent")
    f_fringe = VisualPart(("hair",), "Thick fringe hiding forehead", "source_fact", ("f-fringe",), temporal_scope="permanent")
    f_face = VisualPart(("face",), "Thin face", "source_fact", ("f-face",), temporal_scope="permanent")
    f_eyes = VisualPart(("face",), "Bright green eyes", "source_fact", ("f-eyes",), temporal_scope="permanent")

    merged = resolve_character_appearance(
        (boy,),
        (card,),
        [
            ("01", fk_child, f_build),
            ("02", fk_child, f_knees),
            ("01", fk_child, f_hair),
            ("02", fk_child, f_fringe),
            ("01", fk_child, f_face),
            ("02", fk_child, f_eyes),
        ],
        event_position="02",
    )
    assert merged.parts == (card_build, f_knees, card_hair, f_fringe, card_face, f_eyes)
    assert merged.visual_anchor_en == (
        "Small and skinny, Knobbly knees, Black hair, Thick fringe hiding forehead, Thin face, Bright green eyes."
    )

    # Order-independent deterministic facet sorting (reverse chronological arrival yields identical order).
    merged_rev = resolve_character_appearance(
        (boy,),
        (),
        [
            ("01", fk_child, f_knees),
            ("02", fk_child, f_build),
            ("01", fk_child, f_fringe),
            ("02", fk_child, f_hair),
            ("01", fk_child, f_eyes),
            ("02", fk_child, f_face),
        ],
        event_position="02",
    )
    assert merged_rev.parts == (f_build, f_knees, f_hair, f_fringe, f_face, f_eyes)

    # Same-facet permanent updates replace instead of duplicating (bounded at 2-3 facets per slot).
    f_nose = VisualPart(("face",), "Pointed nose", "source_fact", ("f-nose",), temporal_scope="permanent")
    f_untidy = VisualPart(("hair",), "Untidy jet-black hair", "source_fact", ("f-untidy",), temporal_scope="permanent")
    f_beard = VisualPart(("hair",), "Long silver beard", "source_fact", ("f-beard",), temporal_scope="permanent")
    bounded = resolve_character_appearance(
        (boy,),
        (),
        [
            ("01", fk_child, f_face),
            ("02", fk_child, f_nose),
            ("02", fk_child, f_eyes),
            ("01", fk_child, f_hair),
            ("02", fk_child, f_untidy),
            ("02", fk_child, f_fringe),
            ("02", fk_child, f_beard),
        ],
        event_position="02",
    )
    assert bounded.parts == (f_untidy, f_fringe, f_beard, f_nose, f_eyes)

    # state_change / episodic / clear override the entire faceted slot (no cross-merging with permanent).
    sc_hair = VisualPart(("hair",), "Trimmed white hair", "source_fact", ("f-sc-hair",), temporal_scope="state_change")
    sc_face = VisualPart(("face",), "Flushed cheeks", "source_fact", ("f-sc-face",), temporal_scope="state_change")
    ep_sil = VisualPart(("silhouette",), "Hunched crouch", "source_fact", ("f-ep-sil",), temporal_scope="episodic")
    overridden = resolve_character_appearance(
        (boy,),
        (),
        [
            ("01", fk_child, f_build),
            ("01", fk_child, f_knees),
            ("01", fk_child, f_hair),
            ("01", fk_child, f_fringe),
            ("01", fk_child, f_beard),
            ("01", fk_child, f_face),
            ("01", fk_child, f_eyes),
            ("02", fk_child, sc_hair),
            ("02", fk_child, sc_face),
            ("02", fk_child, ep_sil),
        ],
        event_position="02",
    )
    assert overridden.parts == (ep_sil, sc_hair, f_beard, sc_face)

    # Permanent fact arriving AFTER a state_change also does not merge with the older state_change.
    after_sc = resolve_character_appearance(
        (boy,),
        (),
        [("01", fk_child, sc_face), ("02", fk_child, f_eyes)],
        event_position="02",
    )
    assert after_sc.parts == (f_eyes,)

    # Hair absence (`Completely bald`, `Shaved head`) replaces head hair without merging with color/style,
    # while still preserving facial hair; conflicting lengths (`Long blonde hair` -> `Short cropped hair` / `Buzzcut`) replace cleanly.
    bald = VisualPart(("hair",), "Completely bald", "source_fact", ("f-bald",), temporal_scope="permanent")
    shaved = VisualPart(("hair",), "Shaved head", "source_fact", ("f-shaved",), temporal_scope="permanent")
    long_blonde = VisualPart(("hair",), "Long blonde hair", "source_fact", ("f-long-blonde",), temporal_scope="permanent")
    short_cropped = VisualPart(("hair",), "Short cropped hair", "source_fact", ("f-short-crop",), temporal_scope="permanent")
    buzzcut = VisualPart(("hair",), "Buzzcut", "source_fact", ("f-buzz",), temporal_scope="permanent")

    bald_res = resolve_character_appearance(
        (boy,), (), [("01", fk_child, f_hair), ("01", fk_child, f_beard), ("02", fk_child, bald)], event_position="02",
    )
    assert bald_res.parts == (bald, f_beard)
    shaved_res = resolve_character_appearance(
        (boy,), (), [("01", fk_child, f_hair), ("01", fk_child, f_fringe), ("02", fk_child, shaved)], event_position="02",
    )
    assert shaved_res.parts == (shaved,)
    cropped_res = resolve_character_appearance(
        (boy,), (), [("01", fk_child, long_blonde), ("02", fk_child, short_cropped)], event_position="02",
    )
    assert cropped_res.parts == (short_cropped,)
    buzz_res = resolve_character_appearance(
        (boy,), (), [("01", fk_child, long_blonde), ("02", fk_child, buzzcut)], event_position="02",
    )
    assert buzz_res.parts == (buzzcut,)


def test_mri1_post_jump_age_inference_preserves_delta_and_strict_none_fallback() -> None:
    from linguary.domain.illustration_appearance import (
        LEGACY_HUMAN_FORM_KEY,
        TIME_JUMP_FORM_KEY,
        build_form_key,
    )

    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "human", "child")
    fk_adolescent = build_form_key("human", "human", "adolescent")
    fk_adult = build_form_key("human", "human", "adult")

    infant_frame = VisualPart(("silhouette",), "Compact infant frame", "design_assumption", (), "Младенец")
    swaddle = VisualPart(("upper", "lower"), "Wrapped in blankets", "source_fact", ("f-swaddle",), temporal_scope="permanent")
    black_hair = VisualPart(("hair",), "Jet-black hair", "source_fact", ("f-hair",), temporal_scope="permanent")
    scar = VisualPart(("mark",), "Lightning scar on forehead", "source_fact", ("f-scar",), temporal_scope="permanent")
    glasses = VisualPart(("accessory",), "Round taped glasses", "source_fact", ("f-glasses",), temporal_scope="permanent")
    infant_card = CharacterCard(FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), (infant_frame,))

    # 1. Single TIME_JUMP_FORM_KEY with delta_years=10 is NOT wiped by compatible_with(self),
    #    infers child immediately after jump (even before any post-jump human form), blocks infant card/swaddle,
    #    transfers indelible traits, and unlocks post-jump untagged/ageless facts and human(age_band=None).
    jump_10 = FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump", delta_years=10)
    jump_none = FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump", delta_years=None)
    ageless_boy = FormEvidence(LEGACY_HUMAN_FORM_KEY, "human", None, "03", form_class_en="boy")
    base_facts = [
        ("01", fk_infant, swaddle),
        ("01", fk_infant, black_hair),
        ("01", fk_infant, scar),
        ("025", None, glasses),
    ]
    for forms_seq in (
        (FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), jump_10),
        (FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), jump_10, jump_none),
        (FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), jump_none, jump_10),
    ):
        res = resolve_character_appearance(forms_seq, (infant_card,), base_facts, event_position="025")
        assert res.form_key == fk_child
        assert res.form_label == "human, child"
        assert res.parts == (black_hair, glasses, scar)
        assert "Wrapped in blankets" not in res.visual_anchor_en
        assert "Compact infant frame" not in res.visual_anchor_en

    after_ageless = resolve_character_appearance(
        (FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), jump_10, ageless_boy),
        (infant_card,),
        base_facts,
        event_position="03",
    )
    assert after_ageless.form_key == fk_child
    assert after_ageless.form_label == "human: boy, child"
    assert after_ageless.parts == (black_hair, glasses, scar)

    # 2. Strict refusal when delta_years is None (never guesses child).
    res_strict = resolve_character_appearance(
        (FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), jump_none),
        (infant_card,),
        [("01", fk_infant, swaddle)],
        event_position="025",
    )
    assert res_strict.parts == ()
    assert res_strict.form_key is None
    assert res_strict.form_label is None

    res_strict_ageless = resolve_character_appearance(
        (FormEvidence(fk_infant, "human", "infant", "01", form_class_en="baby"), jump_none, ageless_boy),
        (infant_card,),
        [("01", fk_infant, swaddle), ("025", None, glasses)],
        event_position="03",
    )
    assert res_strict_ageless.form_key == LEGACY_HUMAN_FORM_KEY
    assert res_strict_ageless.form_label == "human: boy"
    assert res_strict_ageless.parts == (glasses,)

    # 3. Full post-jump AgeBand threshold matrix: infant, child, adolescent.
    cases: tuple[tuple[str, str, int, str | None], ...] = (
        (fk_infant, "infant", 4, None),
        (fk_infant, "infant", 5, fk_child),
        (fk_infant, "infant", 13, fk_adolescent),
        (fk_infant, "infant", 18, fk_adult),
        (fk_child, "child", 7, None),
        (fk_child, "child", 8, fk_adolescent),
        (fk_child, "child", 14, fk_adult),
        (fk_adolescent, "adolescent", 5, None),
        (fk_adolescent, "adolescent", 6, fk_adult),
    )
    for pre_key, pre_age, delta, expected_key in cases:
        res = resolve_character_appearance(
            (
                FormEvidence(pre_key, "human", pre_age, "01", form_class_en="person"),  # type: ignore[arg-type]
                FormEvidence(TIME_JUMP_FORM_KEY, None, None, "02", form_class_en="time jump", delta_years=delta),
            ),
            (),
            [("01", pre_key, scar)],
            event_position="025",
        )
        assert res.form_key == expected_key, (pre_age, delta, res)
        if expected_key is None:
            assert res.parts == ()
        else:
            assert res.parts == (scar,)


def test_mri1_standalone_non_jump_none_family_preserves_valid_form_and_keeps_conflicts_and_goblin() -> None:
    from linguary.domain.illustration_appearance import build_form_key

    fk_adult = build_form_key("human", "man", "adult")
    fk_giant = build_form_key(None, "giant", None)
    fk_cat = build_form_key("nonhuman", "tabby cat", None)
    fk_goblin = build_form_key(None, "goblin", None)

    man = FormEvidence(fk_adult, "human", "adult", "01", form_class_en="man")
    giant_none = FormEvidence(fk_giant, None, None, "05", form_class_en="giant")
    giant_same_pos = FormEvidence(fk_giant, None, None, "01", form_class_en="giant")
    cat = FormEvidence(fk_cat, "nonhuman", None, "01", form_class_en="tabby cat")

    build_part = VisualPart(("silhouette",), "Huge broad-shouldered frame", "design_assumption", (), "Великан")
    beard_part = VisualPart(("hair",), "Long tangled black beard", "source_fact", ("f-beard",), temporal_scope="permanent")
    coat_part = VisualPart(("upper",), "Moleskin overcoat", "source_fact", ("f-coat",), temporal_scope="permanent")
    hagrid_card = CharacterCard(man, (build_part, beard_part))

    # 1. Standalone non-jump family=None at a later position (warm-run Hagrid/Harry bug) does NOT erase
    #    the prior DESIGN card or earlier facts, and untagged facts at that position still attach!
    hagrid = resolve_character_appearance(
        (man, giant_none),
        (hagrid_card,),
        [("01", fk_adult, beard_part), ("05", None, coat_part)],
        event_position="05",
    )
    assert hagrid.form_key == fk_adult
    assert hagrid.form_label == "human: man, adult"
    assert hagrid.parts == (build_part, beard_part, coat_part)

    # Same-position non-jump family=None before or after a valid form is also ignored.
    for order in ((giant_same_pos, man), (man, giant_same_pos)):
        same_pos = resolve_character_appearance(order, (hagrid_card,), [("01", fk_adult, beard_part)], event_position="01")
        assert same_pos.form_key == fk_adult
        assert same_pos.parts == (build_part, beard_part)

    # Also preserves prior nonhuman form when a later standalone family=None appears.
    fur = VisualPart(("surface",), "Tabby fur", "source_fact", ("f-fur",), temporal_scope="permanent")
    cat_card = CharacterCard(cat, (fur,))
    cat_res = resolve_character_appearance(
        (cat, FormEvidence(fk_goblin, None, None, "02", form_class_en="creature")),
        (cat_card,),
        [("01", fk_cat, fur)],
        event_position="02",
    )
    assert cat_res.form_key == fk_cat
    assert cat_res.parts == (fur,)

    # 2. Explicit conflict between two valid forms (human + nonhuman) in the same position still yields empty!
    conflict = resolve_character_appearance(
        (man, FormEvidence(fk_adult, "human", "adult", "02", form_class_en="man"), FormEvidence(fk_cat, "nonhuman", None, "02", form_class_en="tabby cat")),
        (hagrid_card,),
        [("01", fk_adult, beard_part)],
        event_position="02",
    )
    assert conflict.parts == ()
    assert conflict.form_key is None

    # 3. Entity whose forms are ALL family=None (e.g. goblin) retains previous behavior.
    ears = VisualPart(("face",), "Pointed ears", "source_fact", ("f-ears",), temporal_scope="permanent")
    suit = VisualPart(("upper",), "Dark waistcoat", "source_fact", ("f-suit",), temporal_scope="permanent")
    goblin = resolve_character_appearance(
        (
            FormEvidence(fk_goblin, None, None, "01", form_class_en="goblin"),
            FormEvidence(fk_goblin, None, None, "02", form_class_en="goblin"),
        ),
        (),
        [("01", None, ears), ("02", None, suit)],
        event_position="02",
    )
    assert goblin.form_key is None
    assert goblin.form_label is None
    assert goblin.parts == (suit,)


def test_mri2_facet_fixes_silhouette_details_five_hair_facets_and_face_eyebrows() -> None:
    from linguary.domain.illustration_appearance import build_form_key

    fk_adult = build_form_key("human", "man", "adult")
    fk_child = build_form_key("human", "boy", "child")
    man = FormEvidence(fk_adult, "human", "adult", "01", form_class_en="man")
    boy = FormEvidence(fk_child, "human", "child", "01", form_class_en="boy")

    # 1. Silhouette: body-part details ("vast, muscular arms", "Thick, fat head", "fat bottom",
    #    "Hands the size of dustbin lids") stay silhouette_detail and never erase overall height/build.
    tall_build = VisualPart(("silhouette",), "Extremely tall, broad build", "source_fact", ("f-tall",), temporal_scope="permanent")
    heavy_build = VisualPart(("silhouette",), "Very heavy build", "source_fact", ("f-heavy",), temporal_scope="permanent")
    for base_build, detail_text in (
        (tall_build, "vast, muscular arms"),
        (tall_build, "Hands the size of dustbin lids"),
        (heavy_build, "Thick, fat head"),
        (heavy_build, "fat bottom"),
    ):
        detail = VisualPart(("silhouette",), detail_text, "source_fact", ("f-det",), temporal_scope="permanent")
        fwd = resolve_character_appearance((man,), (), [("01", fk_adult, base_build), ("02", fk_adult, detail)], event_position="02")
        rev = resolve_character_appearance((man,), (), [("01", fk_adult, detail), ("02", fk_adult, base_build)], event_position="02")
        assert fwd.parts == (base_build, detail), detail_text
        assert rev.parts == (base_build, detail), detail_text

    # Combined overall build + detail replaces both build and detail cleanly.
    combined_sil = VisualPart(
        ("silhouette",), "Small and skinny with knobbly knees", "source_fact", ("f-comb",), temporal_scope="permanent",
    )
    knees = VisualPart(("silhouette",), "Knobbly knees", "source_fact", ("f-knees",), temporal_scope="permanent")
    replaced_sil = resolve_character_appearance(
        (boy,), (), [("01", fk_child, heavy_build), ("01", fk_child, knees), ("02", fk_child, combined_sil)], event_position="02",
    )
    assert replaced_sil.parts == (combined_sil,)

    # 2. Hair (5 facets): "Untidy hair" (head_texture) does not erase "Black hair" (head_color);
    #    "wild eyebrows" (eyebrows) does not erase combined hair+beard or standalone hair/beard.
    black_hair = VisualPart(("hair",), "Black hair", "source_fact", ("f-black",), temporal_scope="permanent")
    untidy_hair = VisualPart(("hair",), "Untidy hair", "source_fact", ("f-untidy",), temporal_scope="permanent")
    for seq in (
        [("01", fk_child, black_hair), ("02", fk_child, untidy_hair)],
        [("01", fk_child, untidy_hair), ("02", fk_child, black_hair)],
    ):
        res = resolve_character_appearance((boy,), (), seq, event_position="02")
        assert res.parts == (black_hair, untidy_hair)

    shaggy_beard = VisualPart(
        ("hair",), "Long, shaggy hair and a wild, tangled beard", "source_fact", ("f-shaggy",), temporal_scope="permanent",
    )
    wild_brows = VisualPart(("hair",), "wild eyebrows", "source_fact", ("f-brows",), temporal_scope="permanent")
    for seq in (
        [("01", fk_adult, black_hair), ("01", fk_adult, shaggy_beard), ("02", fk_adult, wild_brows)],
        [("01", fk_adult, wild_brows), ("02", fk_adult, shaggy_beard), ("03", fk_adult, black_hair)],
    ):
        res = resolve_character_appearance((man,), (), seq, event_position="03")
        assert res.parts == (black_hair, shaggy_beard, wild_brows)

    # Hair clear clears all 5 facets including eyebrows.
    clear_hair = VisualPart(("hair",), "No hair", "source_fact", ("f-ch",), temporal_scope="state_change", operation="clear")
    cleared_hair = resolve_character_appearance(
        (man,), (), [("01", fk_adult, black_hair), ("01", fk_adult, wild_brows), ("02", fk_adult, clear_hair)], event_position="02",
    )
    assert cleared_hair.parts == ()

    # 3. Face: "bushy eyebrows" / "thick dark brows" separated from face_eyes and face_features.
    thin_face = VisualPart(("face",), "Thin face", "source_fact", ("f-face",), temporal_scope="permanent")
    glinting_eyes = VisualPart(("face",), "Glinting black eyes", "source_fact", ("f-eyes",), temporal_scope="permanent")
    bushy_brows = VisualPart(("face",), "bushy eyebrows", "source_fact", ("f-face-brows",), temporal_scope="permanent")
    for seq in (
        [("01", fk_adult, thin_face), ("01", fk_adult, glinting_eyes), ("02", fk_adult, bushy_brows)],
        [("01", fk_adult, bushy_brows), ("02", fk_adult, glinting_eyes), ("02", fk_adult, thin_face)],
    ):
        res = resolve_character_appearance((man,), (), seq, event_position="02")
        assert res.parts == (thin_face, glinting_eyes, bushy_brows)


def test_mri2_safe_permanent_anti_degradation_and_refusal_guards() -> None:
    from linguary.domain.illustration_appearance import build_form_key

    fk_adult = build_form_key("human", "man", "adult")
    fk_child = build_form_key("human", "boy", "child")
    man = FormEvidence(fk_adult, "human", "adult", "01", form_class_en="man")
    boy = FormEvidence(fk_child, "human", "child", "01", form_class_en="boy")

    # 1. later_facets < earlier_facets: narrow redundant repeat ("beard" / "wild beard" / "shaggy hair")
    #    is dropped while keeping richer earlier fact, and coexists with disjoint facets ("wild eyebrows").
    shaggy_beard = VisualPart(
        ("hair",), "Long, shaggy hair and a wild, tangled beard", "source_fact", ("f-shaggy",), temporal_scope="permanent",
    )
    wild_brows = VisualPart(("hair",), "wild eyebrows", "source_fact", ("f-brows",), temporal_scope="permanent")
    for narrow_text in ("beard", "wild beard", "shaggy hair"):
        narrow = VisualPart(("hair",), narrow_text, "source_fact", ("f-narrow",), temporal_scope="permanent")
        res = resolve_character_appearance(
            (man,), (),
            [("01", fk_adult, shaggy_beard), ("02", fk_adult, wild_brows), ("03", fk_adult, narrow)],
            event_position="03",
        )
        assert res.parts == (shaggy_beard, wild_brows), narrow_text

    # Multiple redundant narrow repeats (both shaggy hair + wild beard) both collapse back to richer earlier fact.
    res_multi = resolve_character_appearance(
        (man,), (),
        [
            ("01", fk_adult, shaggy_beard),
            ("02", fk_adult, VisualPart(("hair",), "shaggy hair", "source_fact", ("f-n1",), temporal_scope="permanent")),
            ("03", fk_adult, VisualPart(("hair",), "wild beard", "source_fact", ("f-n2",), temporal_scope="permanent")),
        ],
        event_position="03",
    )
    assert res_multi.parts == (shaggy_beard,)

    # Refusal guards for later_facets < earlier_facets:
    # new color, hair absence, conflicting length/style, or uncovered new keyword MUST NOT be dropped!
    for replacement_text in ("Black beard", "Neat trimmed beard", "Completely bald", "Short cropped hair", "Buzzcut"):
        repl = VisualPart(("hair",), replacement_text, "source_fact", ("f-repl",), temporal_scope="permanent")
        res = resolve_character_appearance(
            (man,), (), [("01", fk_adult, shaggy_beard), ("02", fk_adult, repl)], event_position="02",
        )
        assert res.parts == (repl,), replacement_text

    # 2. Equal facets / equal slots: detailed earlier permanent beats short degraded repeat.
    rich_glasses = VisualPart(
        ("accessory",), "Round glasses held together with lots of Scotch tape", "source_fact", ("f-g1",), temporal_scope="permanent",
    )
    for degraded in ("glasses", "Wears broken glasses."):
        short_g = VisualPart(("accessory",), degraded, "source_fact", ("f-g2",), temporal_scope="permanent")
        res = resolve_character_appearance(
            (boy,), (), [("01", fk_child, rich_glasses), ("02", fk_child, short_g)], event_position="02",
        )
        assert res.parts == (rich_glasses,), degraded

    rich_scar = VisualPart(
        ("mark",), "Very thin scar on his forehead shaped like a bolt of lightning", "source_fact", ("f-s1",), temporal_scope="permanent",
    )
    short_scar = VisualPart(("mark",), "cut-like mark on forehead", "source_fact", ("f-s2",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (boy,), (), [("01", fk_child, rich_scar), ("02", fk_child, short_scar)], event_position="02",
    ).parts == (rich_scar,)

    rich_clothes = VisualPart(
        ("upper", "lower"), "Oversized hand-me-down clothes from his large cousin", "source_fact", ("f-c1",), temporal_scope="permanent",
    )
    short_clothes = VisualPart(("upper", "lower"), "Wears baggy old clothes.", "source_fact", ("f-c2",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (boy,), (), [("01", fk_child, rich_clothes), ("02", fk_child, short_clothes)], event_position="02",
    ).parts == (rich_clothes,)

    rich_build = VisualPart(
        ("silhouette",), "Extremely tall, broad build, twice as tall as a normal man", "source_fact", ("f-b1",), temporal_scope="permanent",
    )
    short_build = VisualPart(("silhouette",), "Very heavy build", "source_fact", ("f-b2",), temporal_scope="permanent")
    muscular_arms = VisualPart(("silhouette",), "vast, muscular arms", "source_fact", ("f-arms",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (man,), (),
        [("01", fk_adult, rich_build), ("02", fk_adult, muscular_arms), ("03", fk_adult, short_build)],
        event_position="03",
    ).parts == (rich_build, muscular_arms)

    # Height marker loss (tall -> omitted) preserves earlier even with equal word count.
    concise_tall = VisualPart(("silhouette",), "Tall, broad build", "source_fact", ("f-tb",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (man,), (), [("01", fk_adult, concise_tall), ("02", fk_adult, short_build)], event_position="02",
    ).parts == (concise_tall,)

    # Refusal guards for equal facets:
    # (a) opposite height/build conflict -> later wins;
    short_skinny = VisualPart(("silhouette",), "Short, skinny build", "source_fact", ("f-ss",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (man,), (), [("01", fk_adult, rich_build), ("02", fk_adult, short_skinny)], event_position="02",
    ).parts == (short_skinny,)

    # (b) color conflict -> later wins;
    rich_cloak = VisualPart(("upper",), "Heavy dark red travelling cloak with silver clasps", "source_fact", ("f-rc",), temporal_scope="permanent")
    black_cloak = VisualPart(("upper",), "Black cloak", "source_fact", ("f-bc",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (man,), (), [("01", fk_adult, rich_cloak), ("02", fk_adult, black_cloak)], event_position="02",
    ).parts == (black_cloak,)

    # (c) intervening clear or state_change blocks earlier permanent from jumping over the boundary;
    clear_g = VisualPart(("accessory",), "No glasses", "source_fact", ("f-gc",), temporal_scope="state_change", operation="clear")
    sc_g = VisualPart(("accessory",), "Brass goggles", "source_fact", ("f-gsc",), temporal_scope="state_change")
    bare_g = VisualPart(("accessory",), "glasses", "source_fact", ("f-gb",), temporal_scope="permanent")
    for barrier in (clear_g, sc_g):
        res_barrier = resolve_character_appearance(
            (boy,), (), [("01", fk_child, rich_glasses), ("02", fk_child, barrier), ("03", fk_child, bare_g)], event_position="03",
        )
        assert res_barrier.parts == (bare_g,), barrier

    # (d) composite clothing ("upper", "lower") is NOT protected against a single-slot ("upper",) change.
    shirt = VisualPart(("upper",), "Plain shirt", "source_fact", ("f-sh",), temporal_scope="permanent")
    assert resolve_character_appearance(
        (boy,), (), [("01", fk_child, rich_clothes), ("02", fk_child, shirt)], event_position="02",
    ).parts == (shirt,)


def test_mri1_underfootwear_only_predicate_and_future_annotations() -> None:
    import ast
    import inspect

    from linguary.domain import illustration_appearance
    from linguary.domain.illustration_appearance import is_underfootwear_only

    for under in (
        "Puts on a pair of socks.",
        "Grey wool sock",
        "Dark stockings",
        "Thick knit stocking",
        "Black wool tights",
        "Barefoot",
        "Bare feet on cold flagstones",
    ):
        assert is_underfootwear_only(under), under

    for outer_or_none in (
        "White socks and brown leather shoes",
        "Heavy leather boots over thick socks",
        "Old trainers with grey socks",
        "Worn sneakers and socks",
        "Warm slippers with wool socks",
        "Leather sandals with socks",
        "Wooden clogs and stockings",
        "Brown loafers and socks",
        "Heavy black boots",
        "Plain leather shoe",
        "",
    ):
        assert not is_underfootwear_only(outer_or_none), outer_or_none

    tree = ast.parse(inspect.getsource(illustration_appearance))
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )


