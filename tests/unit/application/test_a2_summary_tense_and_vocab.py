"""Unit tests for Past Simple enforcement and CEFR A2 vocabulary filtering in English A2 summaries."""
from __future__ import annotations

import pytest

from linguary.adapters.validation import Py3LangidDetector
from linguary.application.reader_text import ReaderTextError, validate_a2_summary

LANGUAGE_DETECTOR = Py3LangidDetector()


def test_a2_summary_accepts_past_simple_and_present_perfect() -> None:
    validate_a2_summary(
        "Harry arrived at school and met Ron. They found a secret door.",
        source_texts=("Harry arrived at school and met Ron near a secret door.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry", "Ron"),
    )
    validate_a2_summary(
        "Mary has stayed in the tower for many years.",
        source_texts=("Mary has stayed in the tower for many years.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Mary",),
    )
    validate_a2_summary(
        "They read the letter and ran down the stairs.",
        source_texts=("They read the letter and ran down the stairs.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
    )


@pytest.mark.parametrize(
    "summary",
    [
        "Harry arrives at school and finds a letter.",
        "The stone is hidden in the castle.",
        "They find a secret room.",
        "It's a dark night in the forest.",
        "There's a map on the table.",
        "He has a secret key in his pocket.",
        "The giant burns the old letter in the fire.",
        "Uncle Vernon drives to a small house by the sea.",
        "Hagrid rows across the cold water.",
        "The old boat shakes in the wind.",
        "A tall man knocks on the wooden door.",
        "The dark shadow scares the young boy.",
        "His uncle locks Harry in the small room.",
        "Ron throws a stone across the yard.",
        "The heavy branch breaks in the storm.",
        "A thief steals the silver key from the table.",
        "Harry fights the angry monster in the hall.",
        "A white owl flies over the dark roof.",
        "The boy climbs up the stone wall.",
        "The cat jumps onto the wooden chair.",
        "The wizard wears a long black coat.",
        "The cold wind kills the small flowers.",
        "Hermione saves her friend from danger.",
        "The old king dies at the end of winter.",
    ],
)
def test_a2_summary_rejects_present_simple_narrative(summary: str) -> None:
    with pytest.raises(ReaderTextError) as exc_info:
        validate_a2_summary(
            summary,
            source_texts=(summary,),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            known_names=("Harry", "Ron", "Hermione", "Hagrid", "Uncle Vernon"),
        )
    assert exc_info.value.reason_code == "a2_summary_present_tense_not_allowed"


def test_a2_summary_validation_priority_order() -> None:
    # 1. ungrammatical Present Simple + for <duration> takes precedence over Present Simple.
    with pytest.raises(ReaderTextError) as exc_for:
        validate_a2_summary(
            "Mary lives in the tall tower for many years.",
            source_texts=("Mary lived in the tall tower.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            known_names=("Mary",),
        )
    assert exc_for.value.reason_code == "a2_summary_ungrammatical_present_for"

    # 2. off-topic summary with Present Simple verb `sails` MUST fail as `a2_summary_off_topic`
    #    strictly BEFORE `a2_summary_present_tense_not_allowed`.
    narrative = (
        "Nick and Allie woke up in Everlost, met Lief in the forest, "
        "and walked toward the Twin Towers."
    )
    with pytest.raises(ReaderTextError) as exc_off_topic:
        validate_a2_summary(
            "Captain Morgan sails across the stormy ocean looking for golden treasure on an empty island.",
            source_texts=("Nick and Allie walked in the forest.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=narrative,
        )
    assert exc_off_topic.value.reason_code == "a2_summary_off_topic"

    # 3. on-topic Present Simple with extra B1 words fails on Present Simple before B1 vocab.
    with pytest.raises(ReaderTextError) as exc_present:
        validate_a2_summary(
            "Nick arrives bewildered and reluctantly decides consequently to enter the forest.",
            source_texts=("Nick entered the forest.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=narrative,
            known_names=("Nick",),
        )
    assert exc_present.value.reason_code == "a2_summary_present_tense_not_allowed"


@pytest.mark.parametrize(
    "summary",
    [
        "Harry read the works of the old wizard in the library.",
        "Lief showed his green leaves to Allie in the forest.",
        "His green leaves fell softly onto the stone path.",
        "People gave Harry many strange looks on the train.",
        "They reached the dark falls before the sun went down.",
        "The dark falls sounded loud in the quiet night.",
        "They kept their secret lives hidden from the village.",
        "The rows of wooden chairs stood empty in the hall.",
        "He checked the locks on the heavy front door.",
        "They took two short breaks along the long road.",
        "The flies buzzed near the warm kitchen lamp.",
        'Hagrid shouted "The train leaves now!" and ran to the gate.',
        "Hagrid shouted “It’s a magic door!” and opened the gate.",
        "Hagrid shouted ‘He knows the truth!’ before they left.",
    ],
)
def test_a2_summary_allows_plural_nouns_and_direct_quotes(summary: str) -> None:
    validate_a2_summary(
        summary,
        source_texts=(summary,),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry", "Hagrid", "Lief", "Allie"),
    )


@pytest.mark.parametrize(
    ("lang", "summary", "source"),
    [
        (
            "de",
            "Der Junge findet einen Brief und geht zur Schule.",
            "Der Junge findet einen Brief und geht zur Schule.",
        ),
        (
            "es",
            "El niño encuentra una carta y va a la escuela.",
            "El niño encuentra una carta y va a la escuela.",
        ),
        (
            "fr",
            "Le garçon trouve une lettre et va à l'école.",
            "Le garçon trouve une lettre et va à l'école.",
        ),
    ],
)
def test_a2_summary_skips_english_tense_and_cefr_checks_for_other_languages(
    lang: str, summary: str, source: str
) -> None:
    validate_a2_summary(
        summary,
        source_texts=(source,),
        source_language=lang,
        language_detector=LANGUAGE_DETECTOR,
    )


def test_a2_summary_b1_vocabulary_filter_rejects_ungrounded_and_allows_story_words() -> None:
    # > 2 non-core A2 words absent from source_texts / narrative_summary / known_names -> rejected.
    with pytest.raises(ReaderTextError) as exc_info:
        validate_a2_summary(
            "Harry felt bewildered and reluctantly stepped inside; consequently he stayed quiet."
            .replace(";", "."),
            source_texts=("Harry opened the door and stepped inside quietly.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=None,
            known_names=("Harry",),
        )
    assert exc_info.value.reason_code == "a2_summary_non_a2_vocabulary"

    # Story vocabulary present in source_texts (`wand`, `owl`, `cauldron`) and names in `known_names`
    # pass cleanly even when `narrative_summary=None`.
    validate_a2_summary(
        "Hagrid helped Harry buy a wand, an owl, and a cauldron before Hogwarts.",
        source_texts=(
            "Harry bought a wand and a cauldron, and Hagrid gave him an owl for Hogwarts.",
        ),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        narrative_summary=None,
        known_names=("Hagrid", "Harry", "Hogwarts"),
    )
