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
from linguary.application.validators.pronunciation import (
    match_glossary_pronunciations,
    merge_glossary_pronunciations,
    verify_candidates,
)
from linguary.domain.glossary import ConceptType, TermStatus
from linguary.domain.processing import GlossarySnapshot, GlossarySnapshotEntry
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
        "b1": "He visited Cauldron yesterday.",
        "b2": "“Through the door,” he said.",
        "b3": "He waited. Through the mist came chaos.",
        "b4": "CHAOS reigned in the English hall.",
        "b5": "We met at Christmas.",
    }
    uk_selection = await verify_candidates(
        [
            _v2_candidate("b1", "Cauldron"),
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


@pytest.mark.asyncio
async def test_uk_dictionary_confirmed_proper_nouns_and_homographs() -> None:
    source = IpaDictPronunciationSource()
    texts = {
        "b1": "Hermione met Beauchamp near the Thames in Edinburgh and Worcestershire.",
        "b2": "He took a train to Reading and visited Bath while studying Polish.",
        "b3": "Reading is fun. Polish the brass. August is warm.",
        "b4": "McGonagall and Hagrid visited the Leaky Cauldron, not lead or tear or bow.",
        "b5": "HERMIONE spoke softly in the hall.",
        "b6": "Hogwarts stood above the lake.",
    }

    # Unambiguous P proper nouns pass in UK even at sentence start and even when in glossary (Guard 1).
    p_selection = await verify_candidates(
        [
            _v2_candidate("b1", "Hermione"),
            _v2_candidate("b1", "Beauchamp"),
            _v2_candidate("b1", "Thames"),
            _v2_candidate("b1", "Edinburgh"),
            _v2_candidate("b1", "Worcestershire"),
            _v2_candidate("b6", "Hogwarts"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-uk-proper",
        proper_name_keys={"hermione", "beauchamp", "thames", "edinburgh", "worcestershire", "hogwarts"},
    )
    assert [(item.form, item.ipa) for item in p_selection.accepted] == [
        ("Hermione", "həˈmaɪəni"),
        ("Beauchamp", "ˈbiːtʃəm"),
        ("Thames", "tɛmz"),
        ("Edinburgh", "ˈɛdɪnbrə"),
        ("Worcestershire", "ˈwʊstəʃə"),
        ("Hogwarts", "ˈhɒɡwɔːts"),
    ]
    assert all(item.evidence.part_of_speech == "proper_noun" for item in p_selection.accepted)
    assert p_selection.skipped == ()

    # P_HOMO entries pass ONLY mid-sentence and are strictly blocked at sentence start.
    mid_selection = await verify_candidates(
        [
            _v2_candidate("b2", "Reading"),
            _v2_candidate("b2", "Bath"),
            _v2_candidate("b2", "Polish"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-uk-proper",
    )
    assert [(item.form, item.ipa) for item in mid_selection.accepted] == [
        ("Reading", "ˈrɛdɪŋ"),
        ("Bath", "bɑːθ"),
        ("Polish", "ˈpəʊlɪʃ"),
    ]

    # True capitonym P_HOMO entries (differing proper vs common IPA) are blocked at sentence start.
    start_selection = await verify_candidates(
        [
            _v2_candidate("b3", "Reading"),
            _v2_candidate("b3", "Polish"),
            _v2_candidate("b3", "August"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-uk-proper",
    )
    assert start_selection.accepted == ()
    assert [skip.reason for skip in start_selection.skipped] == [
        "proper_name",
        "proper_name",
        "proper_name",
    ]

    # Common words inside glossary phrases, names absent from dictionary, ALL-CAPS names, and homographs stay blocked.
    blocked = await verify_candidates(
        [
            _v2_candidate("b4", "McGonagall"),
            _v2_candidate("b4", "Hagrid"),
            _v2_candidate("b4", "Cauldron"),
            _v2_candidate("b4", "lead"),
            _v2_candidate("b4", "tear"),
            _v2_candidate("b4", "bow"),
            _v2_candidate("b5", "HERMIONE"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-uk-proper",
        proper_name_keys={"mcgonagall", "hagrid", "hermione"},
        proper_name_phrases={"leaky cauldron"},
    )
    assert blocked.accepted == ()
    assert {skip.candidate.anchor.quote: skip.reason for skip in blocked.skipped} == {
        "McGonagall": "unknown_context",
        "Hagrid": "unknown_context",
        "Cauldron": "proper_name",
        "lead": "missing_or_ambiguous",
        "tear": "missing_or_ambiguous",
        "bow": "missing_or_ambiguous",
        "HERMIONE": "unknown_context",
    }


@pytest.mark.asyncio
async def test_uk_sentence_initial_p_homo_same_ipa_falls_back_to_common_word_with_guards() -> None:
    source = IpaDictPronunciationSource()
    texts = {
        "b1": "Chaos erupted in the hall.",
        "b2": "Knight bowed to the king.",
        "b3": "May I come in?",
        "b4": "Reading is fun.",
        "b5": "Polish the shoes.",
        "b6": "Hermione Granger said hello.",
        "b7": "Brown walked into the hall.",
        "b8": "Close the door.",
        "b9": "Bow down before the queen.",
    }
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "Chaos"),
            _v2_candidate("b2", "Knight"),
            _v2_candidate("b3", "May"),
            _v2_candidate("b4", "Reading"),
            _v2_candidate("b5", "Polish"),
            _v2_candidate("b6", "Hermione"),
            _v2_candidate("b7", "Brown"),
            _v2_candidate("b8", "Close"),
            _v2_candidate("b9", "Bow"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-uk-p-homo-start",
        proper_name_keys={"hermione", "brown"},
    )
    assert [(item.anchor.block_id, item.form, item.ipa, item.evidence.part_of_speech) for item in selection.accepted] == [
        ("b1", "chaos", "ˈkeɪɒs", None),
        ("b2", "knight", "naɪt", None),
        ("b3", "may", "meɪ", None),
        ("b6", "Hermione", "həˈmaɪəni", "proper_noun"),
    ]
    assert {skip.candidate.anchor.quote: skip.reason for skip in selection.skipped} == {
        "Reading": "proper_name",
        "Polish": "proper_name",
        "Brown": "proper_name",
        "Close": "proper_name",
        "Bow": "proper_name",
    }


@pytest.mark.asyncio
async def test_glossary_approved_matching_boundaries_case_apostrophes_and_priority() -> None:
    """MR 5b: deterministic whole-word matching with priority over dictionary candidates."""
    snapshot = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="McGonagall",
                translation="Макгонагалл",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                pronunciation_ipa="/məˈɡɒnəɡəl/",
            ),
            GlossarySnapshotEntry(
                source_text="O'Brien",
                translation="О’Брайен",
                type=ConceptType.PERSON,
                status=TermStatus.LOCKED,
                pronunciation_ipa="/əʊˈbraɪən/",
            ),
            GlossarySnapshotEntry(
                source_text="Bath",
                translation="Бат",
                type=ConceptType.PLACE,
                status=TermStatus.APPROVED,
                pronunciation_ipa="/bɑːθ/",
            ),
            GlossarySnapshotEntry(
                source_text="Hogwarts",
                translation="Хогвартс",
                type=ConceptType.PLACE,
                status=TermStatus.LOCKED,
                pronunciation_ipa="/ˈhɒɡwɔːts/",
            ),
            GlossarySnapshotEntry(
                source_text="Horcrux",
                translation="крестраж",
                type=ConceptType.FICTIONAL_CONCEPT,
                status=TermStatus.APPROVED,
                pronunciation_ipa="/ˈhɔːkrʌks/",
            ),
            GlossarySnapshotEntry(
                source_text="Flamel",
                translation="Фламель",
                type=ConceptType.PERSON,
                status=TermStatus.SUGGESTED,
            ),
        )
    )
    texts = {
        "b1": "Professor McGonagall met MCGONAGALL and O’Brien near Hogwarts.",
        "b2": "McGonagall's hat, McGonagall’s cloak, McGonagall-style, SubMcGonagall, McGonagalls.",
        "b3": "He took a bath in Bath after finding a horcrux with Flamel.",
    }
    matched = match_glossary_pronunciations(
        snapshot, texts=texts, variant="uk", scope_id="run-gl"
    )
    assert [(item.anchor.block_id, item.anchor.quote, item.form, item.ipa) for item in matched] == [
        ("b1", "McGonagall", "McGonagall", "məˈɡɒnəɡəl"),
        ("b1", "MCGONAGALL", "McGonagall", "məˈɡɒnəɡəl"),
        ("b1", "O’Brien", "O'Brien", "əʊˈbraɪən"),
        ("b1", "Hogwarts", "Hogwarts", "ˈhɒɡwɔːts"),
        ("b3", "Bath", "Bath", "bɑːθ"),
        ("b3", "horcrux", "Horcrux", "ˈhɔːkrʌks"),
    ]
    assert all(item.evidence.kind == "glossary_approved" for item in matched)
    assert all(item.evidence.source_id == "book-glossary" for item in matched)
    # Two occurrences of McGonagall share one hint_id.
    assert matched[0].hint_id == matched[1].hint_id

    # Priority over dictionary lexicon_form on the exact same anchor (`Hogwarts`): no duplicate.
    dict_selection = await verify_candidates(
        [_v2_candidate("b1", "Hogwarts")],
        source=IpaDictPronunciationSource(),
        texts=texts,
        variant="uk",
        scope_id="run-gl",
    )
    assert len(dict_selection.accepted) == 1
    assert dict_selection.accepted[0].evidence.kind == "lexicon_form"

    merged = merge_glossary_pronunciations(dict_selection, matched)
    hogwarts_items = [item for item in merged.accepted if item.anchor.quote == "Hogwarts"]
    assert len(hogwarts_items) == 1
    assert hogwarts_items[0].evidence.kind == "glossary_approved"
    assert hogwarts_items[0].evidence.source_id == "book-glossary"
    spans = [(i.anchor.block_id, i.anchor.start, i.anchor.end) for i in merged.accepted]
    assert len(spans) == len(set(spans))


@pytest.mark.asyncio
async def test_isolated_line_p_homo_toponym_preserves_proper_case_without_breaking_core_words() -> None:
    from linguary.application.pronunciation_projection import project_pronunciations
    from linguary.domain import BlockProcessingResult, BlockTreatment, BlockType, DocumentBlock, SourceReference

    source = IpaDictPronunciationSource()
    texts = {
        "b1": "Surrey",
        "b2": "4 Privet Drive\nLittle Whinging\nSurrey",
        "b3": "Surrey.",
        "b4": "Surrey is south of London.",
        "b5": "Brown walked into the hall.",
        "b6": "Brown.",
        "b7": "4 Privet Drive\nBrown",
    }
    selection = await verify_candidates(
        [
            _v2_candidate("b1", "Surrey"),
            _v2_candidate("b2", "Surrey"),
            _v2_candidate("b3", "Surrey"),
            _v2_candidate("b4", "Surrey"),
            _v2_candidate("b5", "Brown"),
            _v2_candidate("b6", "Brown"),
            _v2_candidate("b7", "Brown"),
        ],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-uk-isolated-surrey",
        proper_name_keys={"surrey", "brown"},
    )
    assert [
        (item.anchor.block_id, item.form, item.ipa, item.evidence.part_of_speech)
        for item in selection.accepted
    ] == [
        ("b1", "Surrey", "ˈsʌri", "proper_noun"),
        ("b2", "Surrey", "ˈsʌri", "proper_noun"),
        ("b3", "Surrey", "ˈsʌri", "proper_noun"),
    ]
    assert {
        (skip.candidate.anchor.block_id, skip.candidate.anchor.quote): skip.reason
        for skip in selection.skipped
    } == {
        ("b4", "Surrey"): "proper_name",
        ("b5", "Brown"): "proper_name",
        ("b6", "Brown"): "proper_name",
        ("b7", "Brown"): "proper_name",
    }

    # Projection preserves capitalization (`preserve_case=True`) for isolated Surrey occurrences.
    blocks = [
        DocumentBlock(id=bid, section_id="s1", order=idx, type=BlockType.PARAGRAPH,
                      text=txt, source_reference=SourceReference("s1.xhtml", f"/p[{idx}]"))
        for idx, (bid, txt) in enumerate(texts.items())
    ]
    by_block = {
        bid: BlockProcessingResult(
            block_id=bid,
            treatment=BlockTreatment.READ_AS_IS,
            pronunciation_assistances=tuple(item for item in selection.accepted if item.anchor.block_id == bid),
        )
        for bid in texts
    }
    projected = project_pronunciations(blocks, by_block)
    assert [(p.block_id, p.quote, p.ipa, p.preserve_case) for p in projected] == [
        ("b1", "Surrey", "/ˈsʌri/", True),
        ("b2", "Surrey", "/ˈsʌri/", True),
        ("b3", "Surrey", "/ˈsʌri/", True),
    ]


async def test_real_glossary_backfill_preserves_dictionary_case_and_blocks_common_name_homographs():
    from linguary.adapters.db.mapping import _decode_pronunciation, _encode_pronunciation
    from linguary.application.block_processing import _backfill_opaque_proper_name_pronunciations
    from linguary.application.validators.pronunciation import PronunciationSelection

    types = {
        "Hogwarts": ConceptType.PLACE, "Muggle": ConceptType.FICTIONAL_CONCEPT,
        "Galleon": ConceptType.TERM, "Sickle": ConceptType.TERM,
        "Professor Dumbledore": ConceptType.PERSON, "Privet Drive": ConceptType.PLACE,
    }
    glossary = GlossarySnapshot(tuple(
        GlossarySnapshotEntry(form, "перевод", kind, TermStatus.APPROVED) for form, kind in types.items()
    ))
    selection = await _backfill_opaque_proper_name_pronunciations(
        PronunciationSelection(), source=IpaDictPronunciationSource(), variant="uk", scope_id="run",
        texts={"b": "At Hogwarts the Muggle held a Galleon and a Sickle near Dumbledore and Privet."},
        glossary=glossary,
    )
    assert [(item.form, item.evidence.dictionary_form) for item in selection.accepted] == [
        ("Hogwarts", "Hogwarts"), ("Muggle", "muggle"), ("Galleon", "galleon"), ("Sickle", "sickle"),
    ]
    from dataclasses import replace

    from linguary.domain.errors import DomainError
    from linguary.domain.pronunciation import APPROVED_TERM_HINT_PREFIX

    term = selection.accepted[1]
    assert term.hint_id.startswith(APPROVED_TERM_HINT_PREFIX)
    assert not selection.accepted[0].hint_id.startswith(APPROVED_TERM_HINT_PREFIX)
    for malformed in ("ph-" + "0" * 64, APPROVED_TERM_HINT_PREFIX, APPROVED_TERM_HINT_PREFIX + "z" * 64):
        with pytest.raises(DomainError):
            replace(term, hint_id=malformed)
    assert _decode_pronunciation(_encode_pronunciation(selection.accepted)) == selection.accepted


async def test_real_compound_ordinary_term_guard_keeps_proper_phrases_blocked():
    from linguary.application.block_processing import _glossary_allowed_term_keys

    glossary = GlossarySnapshot((
        GlossarySnapshotEntry("Draught of Living Death", "напиток", ConceptType.TERM, TermStatus.APPROVED),
    ))
    selection = await verify_candidates(
        [_v2_candidate("b", word) for word in ("Draught", "Living", "Cauldron")],
        source=IpaDictPronunciationSource(), variant="uk", scope_id="run",
        texts={"b": "Try the Draught of Living Death at the Leaky Cauldron."},
        proper_name_phrases={"Leaky Cauldron"}, allowed_compound_term_keys=_glossary_allowed_term_keys(
            glossary, compound=True,
        ),
    )
    assert [item.anchor.quote for item in selection.accepted] == ["Draught"]


async def test_real_term_backfill_skips_place_alias_before_lookup_and_allows_independent_anchor():
    from linguary.application.block_processing import _backfill_opaque_proper_name_pronunciations
    from linguary.application.validators.pronunciation import PronunciationSelection

    glossary = GlossarySnapshot((
        GlossarySnapshotEntry("Sickle", "монета", ConceptType.TERM, TermStatus.APPROVED),
        GlossarySnapshotEntry("Silver Lane", "переулок", ConceptType.PLACE, TermStatus.APPROVED,
                              aliases=("Silver Sickle",)),
    ))

    class Source(IpaDictPronunciationSource):
        def __init__(self):
            self.calls = []

        async def lookup(self, form, variant):
            self.calls.append(form)
            return await super().lookup(form, variant)

    for tail in ("", " and a Sickle"):
        source = Source()
        text = f"We visited Silver Sickle{tail}."
        result = await _backfill_opaque_proper_name_pronunciations(
            PronunciationSelection(), source=source, variant="uk", scope_id="run",
            texts={"b": text}, glossary=glossary,
        )
        assert [item.anchor.start for item in result.accepted if item.form == "Sickle"] == (
            [text.rindex("Sickle")] if tail else []
        )
        assert source.calls.count("sickle") == int(bool(tail))
