"""Tests for grouped IPA reference, variant-clean symbol display, and unnumbered standalone IPA notes."""

from __future__ import annotations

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


def test_standalone_ipa_stays_unnumbered_while_regular_notes_count_sequentially() -> None:
    """Regular notes count `1, 2, 3` while standalone IPA stays unnumbered in reading order."""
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
        (None, None, True),
        (2, "2", False),
        (None, None, True),
        (3, "3", False),
        (None, None, False),
    ]
    assert [item.note.term for item in notes if item.note.is_standalone_ipa] == [
        "mysterious",
        "nonsense",
    ]

    # Direct construction remains backwards-compatible.
    direct_ipa = NumberedNote(2, ipa1)
    assert direct_ipa.display_marker == "2"
    assert NumberedNote(None, loose).display_marker is None
    assert NumberedNote(1, ipa1, marker_label="1").display_marker == "1"


def test_standalone_ipa_assigns_to_owning_part_without_inline_markers() -> None:
    """Each standalone IPA note lands in its owning display part without an inline marker."""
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
    assert [(u.notes[0].note.term, u.notes[0].number, u.notes[0].display_marker) for u in split_units] == [
        ("one", None, None),
        ("two", None, None),
    ]
