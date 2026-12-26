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
    assert after.parts == (face, jacket)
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
    assert ambiguous.parts == ()
