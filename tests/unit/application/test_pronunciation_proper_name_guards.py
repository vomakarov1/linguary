"""Unit tests for lexicon_form proper-name, capitalization, and homograph guards in verify_candidates."""

from __future__ import annotations

import pytest

from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
from linguary.application.llm_dto import (
    PronunciationAnchorResponse,
    PronunciationCandidateResponse,
    PronunciationContextResponse,
)
from linguary.application.ports.pronunciation import SourceEntry, SourceLookupResult
from linguary.application.validators.pronunciation import verify_candidates
from linguary.domain.pronunciation import PronunciationEvidence


def _v2_candidate(block_id: str, quote: str) -> PronunciationCandidateResponse:
    return PronunciationCandidateResponse(
        anchor=PronunciationAnchorResponse(block_id=block_id, quote=quote),
        form=quote,
        context=PronunciationContextResponse(None, None, None, is_proper_name=False),
        selection_reason="unpredictable_spelling",
    )


def _lexicon_entry(form: str, ipa: str, variant: str = "uk") -> SourceEntry:
    sha = "a" * 40
    filename = "en_UK.txt" if variant == "uk" else "en_US.txt"
    license_id = "GPL-3.0" if variant == "uk" else "MIT"
    return SourceEntry(
        form=form,
        ipa=ipa,
        variant=variant,  # type: ignore[arg-type]
        sense=None,
        grammatical_form=None,
        evidence=PronunciationEvidence(
            source_id="ipa-dict",
            source_version=f"ipa-dict@{sha}:parser-1",
            entry_id=f"{filename}:1:{form}",
            sense_id=None,
            part_of_speech=None,
            dictionary_form=form,
            dictionary_ipa=ipa,
            attribution="IPA-Dict",
            kind="lexicon_form",
            license_id=license_id,
            source_uri=f"https://raw.githubusercontent.com/open-dict-data/ipa-dict/{sha}/data/{filename}",
        ),
    )


def _sense_entry(
    form: str,
    ipa: str,
    *,
    variant: str = "uk",
    sense: str = "character name",
    part_of_speech: str = "proper noun",
    grammatical_form: str = "singular",
    proper_name_confirmed: bool = True,
) -> SourceEntry:
    return SourceEntry(
        form=form,
        ipa=ipa,
        variant=variant,  # type: ignore[arg-type]
        sense=sense,
        grammatical_form=grammatical_form,
        proper_name_confirmed=proper_name_confirmed,
        evidence=PronunciationEvidence(
            source_id="synthetic-sense-dict",
            source_version="1",
            entry_id=f"sense:{form}",
            sense_id="s1",
            part_of_speech=part_of_speech,
            dictionary_form=form,
            dictionary_ipa=ipa,
            attribution="Synthetic",
            kind="dictionary_sense",
        ),
    )


class _MappingSource:
    configured = True

    def __init__(self, entries: tuple[SourceEntry, ...]) -> None:
        self._entries = entries

    async def lookup(self, form: str, variant: str) -> SourceLookupResult:
        matches = tuple(
            item for item in self._entries if item.form == form and item.variant == variant
        )
        return SourceLookupResult.found(matches) if matches else SourceLookupResult.missing()


@pytest.mark.asyncio
async def test_guard1_rejects_glossary_proper_names_and_encompassing_phrases_only_when_capitalized() -> None:
    source = IpaDictPronunciationSource()
    texts = {
        "b1": "Hermione met Potter and Beauchamp at the Leaky Cauldron.",
        "b2": "She stirred a cauldron behind the forbidden door.",
        "b3": "Cauldron steam rose from the pot.",
    }
    proper_keys = {"hermione", "potter", "beauchamp"}
    proper_phrases = {"leaky cauldron", "forbidden forest"}

    # US variant has Hermione, Potter, Beauchamp in en_US.txt (lexicon_form).
    us_selection = await verify_candidates(
        [
            _v2_candidate("b1", "Hermione"),
            _v2_candidate("b1", "Potter"),
            _v2_candidate("b1", "Beauchamp"),
            _v2_candidate("b1", "Cauldron"),
        ],
        source=source,
        texts=texts,
        variant="us",
        scope_id="run-1",
        proper_name_keys=proper_keys,
        proper_name_phrases=proper_phrases,
    )
    assert us_selection.accepted == ()
    assert [skip.reason for skip in us_selection.skipped] == [
        "proper_name",
        "proper_name",
        "proper_name",
        "proper_name",
    ]

    # UK variant has unambiguous lexicon_form entries for cauldron and forbidden.
    uk_selection = await verify_candidates(
        [
            _v2_candidate("b1", "Cauldron"),
            _v2_candidate("b2", "cauldron"),
            _v2_candidate("b2", "forbidden"),
            _v2_candidate("b3", "Cauldron"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-1",
        proper_name_keys=proper_keys,
        proper_name_phrases=proper_phrases,
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in uk_selection.accepted] == [
        ("b2", "cauldron"),
        ("b2", "forbidden"),
        ("b3", "Cauldron"),
    ]
    assert [(skip.candidate.anchor.block_id, skip.reason) for skip in uk_selection.skipped] == [
        ("b1", "proper_name"),
    ]


@pytest.mark.asyncio
async def test_guard1_phrase_boundary_does_not_cross_sentence_or_partial_word() -> None:
    texts = {
        "b1": "The roof was leaky. Cauldron stood nearby.",
        "b2": "He visited the Leaky Cauldron’s cellar.",
        "b3": "He visited 'Leaky Cauldron' yesterday.",
        "b4": "Hermione spoke quietly.",
    }
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "Cauldron"),
            _v2_candidate("b2", "Cauldron’s"),
            _v2_candidate("b3", "Cauldron"),
            _v2_candidate("b4", "Hermione"),
        ],
        source=_MappingSource(
            (
                _lexicon_entry("cauldron", "kˈɔːldɹən", "uk"),
                _lexicon_entry("cauldron's", "kˈɔːldɹənz", "uk"),
                _lexicon_entry("hermione", "hɝmiˈoʊni", "uk"),
            )
        ),
        texts=texts,
        variant="uk",
        scope_id="run-1",
        proper_name_keys={"hermione"},
        proper_name_phrases={"leaky cauldron"},
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in selection.accepted] == [
        ("b1", "Cauldron"),
    ]
    assert [(skip.candidate.anchor.block_id, skip.reason) for skip in selection.skipped] == [
        ("b2", "proper_name"),
        ("b3", "proper_name"),
        ("b4", "proper_name"),
    ]


@pytest.mark.asyncio
async def test_guards_do_not_affect_sense_disambiguated_proper_name_confirmed_source() -> None:
    sense_source = _MappingSource((_sense_entry("Bath", "bɑːθ", proper_name_confirmed=True),))
    cand = PronunciationCandidateResponse(
        anchor=PronunciationAnchorResponse(block_id="b1", quote="Bath"),
        form="Bath",
        context=PronunciationContextResponse(
            meaning_in_context="character name",
            part_of_speech="proper noun",
            grammatical_form="singular",
            is_proper_name=True,
        ),
        selection_reason="unpredictable_spelling",
    )
    selection = await verify_candidates(
        [cand],
        source=sense_source,
        texts={"b1": "He visited Bath yesterday."},
        variant="uk",
        scope_id="run-1",
        proper_name_keys={"bath"},
        proper_name_phrases={"visited bath"},
    )
    assert len(selection.accepted) == 1
    assert selection.accepted[0].anchor.quote == "Bath"
    assert selection.skipped == ()


@pytest.mark.asyncio
async def test_guard2_rejects_mid_sentence_capitalized_allows_sentence_start_all_caps_and_allowlist() -> None:
    ipa_source = IpaDictPronunciationSource()
    texts = {
        "b1": "He visited Bath yesterday.",
        "b2": "“Through the door,” he said.",
        "b3": "He waited. Through the mist came chaos.",
        "b4": "CHAOS reigned in the English hall.",
        "b5": "We met at Christmas.",
    }
    uk_selection = await verify_candidates(
        [
            _v2_candidate("b1", "Bath"),
            _v2_candidate("b2", "Through"),
            _v2_candidate("b3", "Through"),
            _v2_candidate("b4", "CHAOS"),
            _v2_candidate("b4", "English"),
        ],
        source=ipa_source,
        texts=texts,
        variant="uk",
        scope_id="run-1",
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in uk_selection.accepted] == [
        ("b2", "Through"),
        ("b3", "Through"),
        ("b4", "CHAOS"),
        ("b4", "English"),
    ]
    assert [(skip.candidate.anchor.block_id, skip.reason) for skip in uk_selection.skipped] == [
        ("b1", "proper_name"),
    ]

    us_christmas = await verify_candidates(
        [_v2_candidate("b5", "Christmas")],
        source=ipa_source,
        texts=texts,
        variant="us",
        scope_id="run-1",
    )
    assert len(us_christmas.accepted) == 1
    assert us_christmas.accepted[0].anchor.quote == "Christmas"

    # Synthetic lexicon_form entries verify allowlist days/months (Wednesday, February) even where en_US has 2 IPAs.
    lex_source = _MappingSource(
        (
            _lexicon_entry("wednesday", "ˈwɛnzdeɪ", "uk"),
            _lexicon_entry("february", "ˈfɛbɹuəɹi", "uk"),
            _lexicon_entry("bath", "bˈɑːθ", "uk"),
        )
    )
    allow_selection = await verify_candidates(
        [
            _v2_candidate("b1", "Wednesday"),
            _v2_candidate("b2", "February"),
            _v2_candidate("b3", "Bath"),
        ],
        source=lex_source,
        texts={
            "b1": "They arrived on Wednesday morning.",
            "b2": "It snowed in February again.",
            "b3": "They went to Bath again.",
        },
        variant="uk",
        scope_id="run-1",
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in allow_selection.accepted] == [
        ("b1", "Wednesday"),
        ("b2", "February"),
    ]
    assert [(skip.candidate.anchor.block_id, skip.reason) for skip in allow_selection.skipped] == [
        ("b3", "proper_name"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "homograph",
    ["row", "rows", "entrance", "entrances", "sewer", "sewers", "house", "number"],
)
async def test_guard3_rejects_single_entry_lexicon_homographs(homograph: str) -> None:
    lex_source = _MappingSource((_lexicon_entry(homograph, "fˈoʊk", "us"),))
    selection = await verify_candidates(
        [_v2_candidate("b1", homograph)],
        source=lex_source,
        texts={"b1": f"The {homograph} was quiet."},
        variant="us",
        scope_id="run-1",
    )
    assert selection.accepted == ()
    assert [skip.reason for skip in selection.skipped] == ["missing_or_ambiguous"]

    # Also confirm real ipa-dict entries for base homographs are rejected.
    if homograph in {"row", "entrance", "sewer", "house", "number"}:
        real_selection = await verify_candidates(
            [_v2_candidate("b1", homograph)],
            source=IpaDictPronunciationSource(),
            texts={"b1": f"The {homograph} was quiet."},
            variant="us",
            scope_id="run-1",
        )
        assert real_selection.accepted == ()
        assert [skip.reason for skip in real_selection.skipped] == ["missing_or_ambiguous"]


@pytest.mark.asyncio
async def test_guard2_rejects_names_after_title_abbreviations_and_initials_but_accepts_real_sentences() -> None:
    source = _MappingSource(
        (
            _lexicon_entry("beauchamp", "bˈoʊtʃæmp", "us"),
            _lexicon_entry("bath", "bˈæθ", "us"),
            _lexicon_entry("hermione", "hɝmˈaɪəni", "us"),
            _lexicon_entry("potter", "pˈɑtɝ", "us"),
            _lexicon_entry("through", "θɹˈu", "us"),
        )
    )
    texts = {
        "b1": "Mr. Beauchamp entered silently.",
        "b2": "Mrs. Bath arrived early.",
        "b3": "Dr. Hermione checked the chart.",
        "b4": "I saw Mr. H. Potter near the gate.",
        "b5": "He stopped. Through the door came light.",
        "b6": "Wait... Through the door came light.",
        "b7": "He didn't. Through the door came light.",
    }
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "Beauchamp"),
            _v2_candidate("b2", "Bath"),
            _v2_candidate("b3", "Hermione"),
            _v2_candidate("b4", "Potter"),
            _v2_candidate("b5", "Through"),
            _v2_candidate("b6", "Through"),
            _v2_candidate("b7", "Through"),
        ],
        source=source,
        texts=texts,
        variant="us",
        scope_id="run-1",
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in selection.accepted] == [
        ("b5", "Through"),
        ("b6", "Through"),
        ("b7", "Through"),
    ]
    assert [(skip.candidate.anchor.block_id, skip.reason) for skip in selection.skipped] == [
        ("b1", "proper_name"),
        ("b2", "proper_name"),
        ("b3", "proper_name"),
        ("b4", "proper_name"),
    ]


@pytest.mark.asyncio
async def test_guard2_accepts_comma_introduced_direct_speech_and_rejects_bare_commas_or_closing_quotes() -> None:
    source = _MappingSource(
        (
            _lexicon_entry("through", "θɹˈuː", "uk"),
            _lexicon_entry("thoroughly", "θˈʌɹəli", "uk"),
            _lexicon_entry("hermione", "hɝmiˈoʊni", "uk"),
            _lexicon_entry("bath", "bˈɑːθ", "uk"),
        )
    )
    texts = {
        "b1": "He said, “Through the door!”",
        "b2": "He said, ‘Through the door!’",
        "b3": 'She whispered, "Thoroughly strange."',
        "b4": "Harry, Hermione waited outside.",
        "b5": "They left London, Bath behind.",
        "b6": '"Hello," Bath said.',
    }
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "Through"),
            _v2_candidate("b2", "Through"),
            _v2_candidate("b3", "Thoroughly"),
            _v2_candidate("b4", "Hermione"),
            _v2_candidate("b5", "Bath"),
            _v2_candidate("b6", "Bath"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-1",
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in selection.accepted] == [
        ("b1", "Through"),
        ("b2", "Through"),
        ("b3", "Thoroughly"),
    ]
    assert [(skip.candidate.anchor.block_id, skip.reason) for skip in selection.skipped] == [
        ("b4", "proper_name"),
        ("b5", "proper_name"),
        ("b6", "proper_name"),
    ]


@pytest.mark.asyncio
async def test_guard1_rejects_all_caps_and_possessive_glossary_names_while_allowing_all_caps_normal_word() -> None:
    source = _MappingSource(
        (
            _lexicon_entry("hermione", "hɝmˈaɪəni", "us"),
            _lexicon_entry("hermione's", "hɝmˈaɪəniz", "us"),
            _lexicon_entry("potter's", "pˈɑtɝz", "us"),
            _lexicon_entry("thoroughly", "θˈɝoʊli", "us"),
        )
    )
    texts = {
        "b1": "HERMIONE! Look at POTTER'S cloak!",
        "b2": "Hermione’s book lay on the desk.",
        "b3": "He was THOROUGHLY amazed.",
    }
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "HERMIONE"),
            _v2_candidate("b1", "POTTER'S"),
            _v2_candidate("b2", "Hermione’s"),
            _v2_candidate("b3", "THOROUGHLY"),
        ],
        source=source,
        texts=texts,
        variant="us",
        scope_id="run-1",
        proper_name_keys={"hermione", "potter"},
    )
    assert [(item.anchor.block_id, item.anchor.quote) for item in selection.accepted] == [
        ("b3", "THOROUGHLY"),
    ]
    assert [(skip.candidate.anchor.quote, skip.reason) for skip in selection.skipped] == [
        ("HERMIONE", "proper_name"),
        ("POTTER'S", "proper_name"),
        ("Hermione’s", "proper_name"),
    ]


@pytest.mark.asyncio
async def test_v2_common_difficult_words_pass_with_ipa_dict() -> None:
    source = IpaDictPronunciationSource()
    texts = {"b1": "The colonel studied the chaos thoroughly."}
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "colonel"),
            _v2_candidate("b1", "chaos"),
            _v2_candidate("b1", "thoroughly"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-1",
    )
    assert [item.form for item in selection.accepted] == ["colonel", "chaos", "thoroughly"]
    assert selection.skipped == ()
