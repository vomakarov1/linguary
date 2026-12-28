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
    outfit = VisualPart(("upper", "lower"), "Long dress", "design_assumption")
    card = CharacterCard(human, (face, outfit))
    jacket = VisualPart(("upper",), "Short jacket", "source_fact", ("jacket",))
    facts = [("02", "human", jacket)]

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
    human_robe = VisualPart(("upper", "lower"), "Plain dark robe", "design_assumption", (), "Тёмная мантия")
    cat_card = CharacterCard(cat, (cat_part,))
    human_card = CharacterCard(human, (human_part, human_robe))
    facts = [("01", cat.form_key, cat_part), ("02", human.form_key, human_part)]

    as_cat = resolve_character_appearance((cat, human), (cat_card, human_card), facts, event_position="01")
    as_human = resolve_character_appearance((cat, human), (cat_card, human_card), facts, event_position="02")

    assert as_cat.form_key == cat.form_key
    assert as_cat.form_label == "nonhuman: tabby cat"
    assert as_cat.parts == (cat_part,)
    assert "bun" not in as_cat.visual_anchor_en and "robe" not in as_cat.visual_anchor_en
    assert as_human.form_key == human.form_key
    assert as_human.form_label == "human: woman, adult"
    assert as_human.parts == (human_part, human_robe)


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


def test_local_garment_source_fact_suppresses_upper_and_lower_design_assumptions_preserving_accessory_and_anatomy() -> None:
    human = FormEvidence("human", "human", "child", "01", form_class_en="boy")
    hair = VisualPart(("hair",), "Untidy black hair", "source_fact", ("f-hair",))
    glasses = VisualPart(("accessory",), "Round taped glasses", "design_assumption", (), "Очки")
    face = VisualPart(("face",), "Thin face", "design_assumption", (), "Лицо")
    default_upper = VisualPart(("upper",), "Plain dark shirt", "design_assumption", (), "Верх")
    default_lower = VisualPart(("lower",), "Plain dark trousers", "design_assumption", (), "Низ")
    card = CharacterCard(human, (hair, face, default_upper, default_lower, glasses))

    # No local clothing fact -> card's default upper & lower assumptions stay active.
    base = resolve_character_appearance(
        (human,), (card,), [("01", "human", hair)], event_position="02"
    )
    assert base.parts == (hair, face, default_upper, default_lower, glasses)

    # Local upper fact -> suppresses BOTH upper and lower design assumptions, keeps hair/face/glasses.
    school_robe = VisualPart(("upper",), "Black school cloak", "source_fact", ("f-robe",))
    with_upper = resolve_character_appearance(
        (human,), (card,), [("01", "human", hair), ("02", "human", school_robe)], event_position="02"
    )
    assert with_upper.parts == (hair, face, school_robe, glasses)

    # Local lower fact -> also suppresses BOTH upper and lower design assumptions, keeps hair/face/glasses.
    wool_trousers = VisualPart(("lower",), "Heavy wool trousers", "source_fact", ("f-trousers",))
    with_lower = resolve_character_appearance(
        (human,), (card,), [("01", "human", hair), ("02", "human", wool_trousers)], event_position="02"
    )
    assert with_lower.parts == (hair, face, wool_trousers, glasses)
