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
