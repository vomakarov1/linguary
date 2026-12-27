"""Tests for grouped IPA reference, variant-clean symbol display, and letter IPA markers."""

from __future__ import annotations

import pytest

from linguary.application.layout.ipa_reference import (
    _GROUP_BY_SYMBOL,
    IPA_GROUP_LABELS,
    IPA_REFERENCE,
    IpaSymbol,
    ipa_symbol_display,
)
from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.units import (
    NumberedNote,
    block_units,
    ipa_marker_label,
)
from linguary.domain import (
    BlockSegment,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    SourceReference,
)


def _block(text: str, segments: tuple[BlockSegment, ...] = ()) -> DocumentBlock:
    return DocumentBlock.create(
        document_id="book-1",
        section_id="section-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter.xhtml",
            structural_path="/body/p[1]",
        ),
        segments=segments,
    )


def _regular_note(marker_end: int | None, body: str) -> LayoutNote:
    return LayoutNote(
        labels=(),
        term=None,
        ipa=None,
        variant=None,
        body=(body,),
        marker_end=marker_end,
        origin="language_note",
        difficulty_kinds=(),
    )


def _standalone_ipa_note(marker_end: int | None, term: str, ipa: str) -> LayoutNote:
    return LayoutNote(
        labels=("Произношение.",),
        term=term,
        ipa=ipa,
        variant="uk",
        body=(),
        marker_end=marker_end,
        origin="pronunciation",
        difficulty_kinds=(),
        is_standalone_ipa=True,
    )


def test_ipa_reference_groups_and_three_arg_backwards_compatibility() -> None:
    """Every `IPA_REFERENCE` entry has a canonical group; 3-arg `IpaSymbol` keeps `group == ""`."""
    group_labels = dict(IPA_GROUP_LABELS)
    assert tuple(group_labels) == (
        "short_vowels",
        "long_vowels",
        "diphthongs",
        "consonants",
        "stress",
    )
    seen_groups: set[str] = set()
    for item in IPA_REFERENCE:
        assert item.group in group_labels
        assert _GROUP_BY_SYMBOL[item.symbol] == item.group
        seen_groups.add(item.group)
    assert seen_groups == set(group_labels)

    by_symbol = {item.symbol: item for item in IPA_REFERENCE}
    assert by_symbol["ɪ"].group == "short_vowels"
    assert by_symbol["i"].group == "short_vowels"
    assert by_symbol["ɜ"].group == "short_vowels"
    assert by_symbol["ɝ"].group == "short_vowels"
    assert by_symbol["iː"].group == "long_vowels"
    assert by_symbol["ɜː"].group == "long_vowels"
    assert by_symbol["əʊ"].group == "diphthongs"
    assert by_symbol["ʊə"].group == "diphthongs"
    assert by_symbol["tʃ"].group == "consonants"
    assert by_symbol["w"].group == "consonants"
    assert by_symbol["ˈ"].group == "stress"
    assert by_symbol["ˌ"].group == "stress"
    assert by_symbol["ː"].group == "stress"

    assert by_symbol["tʃ"].description == "более твёрдое, чем русское «ч»"
    assert (
        by_symbol["ɜː"].description
        == "долгое напряжённое «э» (похоже на «ё» без «й», губы не округлять)"
    )

    legacy = IpaSymbol("x", "ex /x/", "desc")
    assert legacy.group == ""


def test_ipa_symbol_display_cleans_uk_and_us_variant_noise() -> None:
    """`ipa_symbol_display` removes cross-variant noise for single-variant books and preserves defaults otherwise."""
    by_symbol = {item.symbol: item for item in IPA_REFERENCE}

    assert ipa_symbol_display(by_symbol["əʊ"], ipa_variants=frozenset({"uk"})) == (
        "go /ɡəʊ/",
        "от неясного звука к «у»",
    )
    assert ipa_symbol_display(by_symbol["i"], ipa_variants=frozenset({"UK"})) == (
        "happy /ˈhæpi/",
        "чистое безударное «и» (в конце слова или перед гласным)",
    )
    assert ipa_symbol_display(by_symbol["ɒ"], ipa_variants=frozenset({"uk"})) == (
        "hot /hɒt/",
        "краткое открытое «о»",
    )
    for symbol_key in ("əʊ", "i", "ɒ"):
        ex, desc = ipa_symbol_display(by_symbol[symbol_key], ipa_variants=frozenset({"uk"}))
        assert "US" not in ex and "US" not in desc
        assert "(UK)" not in ex and "(UK)" not in desc

    assert ipa_symbol_display(by_symbol["oʊ"], ipa_variants=frozenset({"us"})) == (
        "go /ɡoʊ/",
        "от «о» к «у»",
    )
    assert ipa_symbol_display(by_symbol["i"], ipa_variants=frozenset({"us"})) == (
        "happy /ˈhæpi/",
        "чистое «и» (безударное в конце слова/перед гласным или долгое)",
    )
    assert ipa_symbol_display(by_symbol["ɑ"], ipa_variants=frozenset({"us"})) == (
        "father /ˈfɑðɝ/",
        "глубокое «а»",
    )
    assert ipa_symbol_display(by_symbol["ɔ"], ipa_variants=frozenset({"us"})) == (
        "law /lɔ/",
        "открытое «о»",
    )
    assert ipa_symbol_display(by_symbol["ɝ"], ipa_variants=frozenset({"us"})) == (
        "bird /bɝd/",
        "«ё» с призвуком «р»",
    )
    for symbol_key in ("oʊ", "i", "ɑ", "ɔ", "ɝ"):
        ex, desc = ipa_symbol_display(by_symbol[symbol_key], ipa_variants=frozenset({"us"}))
        assert "UK" not in ex and "UK" not in desc
        assert "(US)" not in ex and "(US)" not in desc

    # Default, empty, and mixed variants preserve full two-variant wording.
    for variant_arg in (None, frozenset(), frozenset({"uk", "us"})):
        assert ipa_symbol_display(by_symbol["əʊ"], ipa_variants=variant_arg) == (
            by_symbol["əʊ"].example,
            by_symbol["əʊ"].description,
        )
        assert ipa_symbol_display(by_symbol["i"], ipa_variants=variant_arg) == (
            by_symbol["i"].example,
            by_symbol["i"].description,
        )

    # Custom/unlisted symbol falls back to its own fields.
    custom = IpaSymbol("?", "test /?/", "прочее")
    assert ipa_symbol_display(custom, ipa_variants=frozenset({"uk"})) == ("test /?/", "прочее")
    # Alias `variants=` is also accepted.
    assert ipa_symbol_display(by_symbol["əʊ"], variants=frozenset({"uk"})) == (
        "go /ɡəʊ/",
        "от неясного звука к «у»",
    )


def test_ipa_marker_label_bijective_base26() -> None:
    """`ipa_marker_label` produces bijective base-26 labels (`a..z`, `aa..az`, `ba..`)."""
    assert ipa_marker_label(1) == "a"
    assert ipa_marker_label(2) == "b"
    assert ipa_marker_label(26) == "z"
    assert ipa_marker_label(27) == "aa"
    assert ipa_marker_label(28) == "ab"
    assert ipa_marker_label(52) == "az"
    assert ipa_marker_label(53) == "ba"
    assert ipa_marker_label(702) == "zz"
    assert ipa_marker_label(703) == "aaa"
    with pytest.raises(ValueError):
        ipa_marker_label(0)
    with pytest.raises(ValueError):
        ipa_marker_label(-3)


def test_standalone_ipa_uses_separate_letter_numbering_without_gaps() -> None:
    """Regular notes count `1, 2, 3` while standalone IPA counts `a, b, c`; direct `NumberedNote(2, ...)` stays compatible."""
    block = _block("a" * 60)
    reg1 = _regular_note(10, "первая")
    ipa1 = _standalone_ipa_note(20, "mysterious", "/mɪˈstɪərɪəs/")
    reg2 = _regular_note(30, "вторая")
    ipa2 = _standalone_ipa_note(35, "nonsense", "/ˈnɒnsəns/")
    reg3 = _regular_note(40, "третья")
    loose = _regular_note(None, "без маркера")

    units = block_units(
        block,
        None,
        (BlockTreatment.READ_AS_IS,),
        (reg3, ipa2, loose, reg1, ipa1, reg2),
        {},
    )
    assert len(units) == 1
    notes = units[0].notes
    assert [(item.number, item.display_marker, item.note.is_standalone_ipa) for item in notes] == [
        (1, "1", False),
        (1, "a", True),
        (2, "2", False),
        (2, "b", True),
        (3, "3", False),
        (None, None, False),
    ]
    assert notes[1].marker_label == "a"
    assert notes[3].marker_label == "b"

    # Direct construction without `marker_label` remains backwards-compatible.
    direct_ipa = NumberedNote(2, ipa1)
    assert direct_ipa.display_marker == "2"
    assert NumberedNote(None, loose).display_marker is None
    assert NumberedNote(1, ipa1, marker_label="a").display_marker == "a"


def test_standalone_ipa_letter_numbering_restarts_per_part_and_rolls_over_26() -> None:
    """Each display part restarts `a, b, ...`, and >26 standalone IPA notes roll over to `aa`."""
    segments = (BlockSegment(0, 10, 0), BlockSegment(10, 20, 1))
    split_block = _block("a" * 20, segments)
    split_units = block_units(
        split_block,
        None,
        (BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        (
            _standalone_ipa_note(5, "one", "/wʌn/"),
            _standalone_ipa_note(15, "two", "/tuː/"),
        ),
        {},
    )
    assert [u.notes[0].display_marker for u in split_units] == ["a", "a"]

    many_block = _block("a" * 100)
    many_notes = tuple(
        _standalone_ipa_note(i, f"w{i}", "/w/") for i in range(1, 29)
    )
    many_units = block_units(
        many_block,
        None,
        (BlockTreatment.READ_AS_IS,),
        many_notes,
        {},
    )
    markers = [item.display_marker for item in many_units[0].notes]
    assert markers[0] == "a"
    assert markers[25] == "z"
    assert markers[26] == "aa"
    assert markers[27] == "ab"
