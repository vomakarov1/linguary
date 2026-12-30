"""XHTML for the legend, the IPA key, and who-is-who.

The writer places these documents. The lines, signs, and entries are already
on the layout. An empty tuple is not a document.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.writer import _XHTML_NAMESPACE, _sub, _xhtml_document
from linguary.application.layout.ipa_reference import (
    IPA_GROUP_LABELS,
    IpaSymbol,
    _GROUP_BY_SYMBOL,
    ipa_symbol_display,
)
from linguary.application.layout.review import ReviewEntry
from linguary.application.layout.speech_guide import SpeechGuide
from linguary.application.layout.who_is_who import WhoEntry
from linguary.domain import ConceptType
from linguary.domain.pronunciation_normalize import normalize_display_ipa

LEGEND_TITLE = "Как устроена эта книга"
IPA_KEY_TITLE = "Ключ к транскрипции"
WHO_IS_WHO_TITLE = "Кто есть кто"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_LEGEND_EXAMPLE_WORD = "mysterious"
_LEGEND_EXAMPLE_RAW_IPA = "/mɪˈstɪərɪəs/"
_LEGEND_EXAMPLE_GLOSS = "таинственный"


def _legend_example_ipa(ipa_variants: Collection[str]) -> str:
    active_variants = {
        item.strip().lower() for item in ipa_variants if isinstance(item, str) and item.strip()
    }
    display_variant = "uk" if "uk" in active_variants else "us"
    return normalize_display_ipa(
        _LEGEND_EXAMPLE_RAW_IPA,
        variant=display_variant,
        form=_LEGEND_EXAMPLE_WORD,
    )


def _lang_attrs(lang: str) -> dict[str, str]:
    """Return both `lang` and `xml:lang` attributes for EPUB 3 XHTML compatibility."""
    return {"lang": lang, _XML_LANG: lang}


_IPA_INTRO = (
    "Здесь только знаки, которые встречаются в этой книге. "
    "Русские соответствия приблизительны."
)
_IPA_UK_NON_RHOTIC_NOTE = (
    "В британском произношении буква r на конце слова и перед согласными обычно не произносится "
    "(car /kɑː/, bird /bɜːd/)."
)
_IPA_FALLBACK_GROUP_LABEL = "Прочие знаки"
_REVIEW_INTRO = (
    "Эти слова уже объяснялись и снова встретятся в главе. "
    "В тексте главы примечания к ним не повторяются."
)
_SPEECH_GUIDE_INTRO = (
    "В репликах этой главы встречаются разговорные и диалектные сокращения:"
)
_GROUP_LABELS = {
    ConceptType.PERSON: "Персонажи",
    ConceptType.PLACE: "Места",
}
_ROMAN = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)


def legend_document(
    lines: Sequence[str],
    *,
    language: str,
    stylesheet: str,
    source_language: str | None = None,
    include_example: bool = False,
    english_help: bool = False,
    has_translation: bool = True,
    has_standalone_ipa: bool = False,
    has_speakers: bool = False,
    ipa_variants: Collection[str] = (),
) -> etree._Element:
    """One paragraph per legend sentence."""
    root = _xhtml_document(title=LEGEND_TITLE, language=language, stylesheet=stylesheet)
    body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
    section = _sub(
        body,
        "section",
        {"id": "legend", "class": "lg-sec lg-newpage", **_lang_attrs(language)},
    )
    _sub(section, "h1").text = LEGEND_TITLE
    for line in lines:
        _sub(section, "p").text = line
    if include_example and source_language == "en":
        example_ipa = _legend_example_ipa(ipa_variants)
        if english_help and not has_translation:
            _append_english_help_legend_example(
                section,
                language=language,
                source_language=source_language,
                has_standalone_ipa=has_standalone_ipa,
                has_speakers=has_speakers,
                example_ipa=example_ipa,
            )
        else:
            _append_english_legend_example(
                section,
                language=language,
                source_language=source_language,
                has_standalone_ipa=has_standalone_ipa,
                has_speakers=has_speakers,
                example_ipa=example_ipa,
            )
    return root


def _append_english_help_legend_example(
    section: etree._Element,
    *,
    language: str,
    source_language: str,
    has_standalone_ipa: bool = False,
    has_speakers: bool = False,
    example_ipa: str = _LEGEND_EXAMPLE_RAW_IPA,
) -> None:
    """Append an original-only English-help mini-example (no translation line)."""
    _sub(section, "h2").text = "Пример"
    unit = _sub(section, "div", {"class": "lg-unit lg-end"})
    source = _sub(
        unit,
        "p",
        {"class": "lg-src", "lang": source_language, _XML_LANG: source_language},
    )
    source.text = "She looked up with a faint"
    ref1 = _sub(source, "span", {"class": "lg-example-ref"})
    _sub(ref1, "sup").text = "1"
    if has_standalone_ipa:
        ref1.tail = ", mysterious smile and couldn’t help laughing"
    else:
        ref1.tail = " smile and couldn’t help laughing"
    ref2 = _sub(source, "span", {"class": "lg-example-ref"})
    _sub(ref2, "sup").text = "2"
    ref2.tail = "."

    notes = _sub(
        unit,
        "ol",
        {"class": "lg-notes", **_lang_attrs(language)},
    )
    item1 = _sub(notes, "li", {"id": "lg-legend-ex1"})
    num1 = _sub(item1, "span", {"class": "lg-num"})
    num1.text = "1"
    num1.tail = " "
    _sub(
        item1,
        "span",
        {"class": "lg-note-body", **_lang_attrs(source_language)},
    ).text = "weak, soft, hard to see"

    item2 = _sub(notes, "li", {"id": "lg-legend-ex2"})
    num2 = _sub(item2, "span", {"class": "lg-num"})
    num2.text = "2"
    num2.tail = " "
    _sub(
        item2,
        "span",
        {"class": "lg-note-body", **_lang_attrs(source_language)},
    ).text = "She could not stop herself from laughing."

    if has_standalone_ipa:
        aux_notes = _sub(
            unit,
            "ul",
            {"class": "lg-notes-aux", **_lang_attrs(language)},
        )
        group_item = _sub(aux_notes, "li", {"class": "lg-note-plain lg-ipa-group"})
        ipa_item = _sub(
            group_item, "span", {"class": "lg-ipa-item", "id": "lg-legend-ex-ipa"}
        )
        ipa_term = _sub(
            ipa_item, "span", {"class": "lg-term", **_lang_attrs(source_language)}
        )
        ipa_term.text = _LEGEND_EXAMPLE_WORD
        ipa_term.tail = " "
        _sub(ipa_item, "span", {"class": "lg-ipa"}).text = example_ipa

    if has_speakers:
        _append_speaker_legend_example(
            section,
            language=language,
            source_language=source_language,
        )


def _append_english_legend_example(
    section: etree._Element,
    *,
    language: str,
    source_language: str,
    has_standalone_ipa: bool = False,
    has_speakers: bool = False,
    example_ipa: str = _LEGEND_EXAMPLE_RAW_IPA,
) -> None:
    """Append a compact, book-neutral reading-unit mini-example to the legend."""
    _sub(section, "h2").text = "Пример"
    unit = _sub(section, "div", {"class": "lg-unit lg-end"})
    source = _sub(
        unit,
        "p",
        {"class": "lg-src", "lang": source_language, _XML_LANG: source_language},
    )
    source.text = "She looked up with a faint"
    ref1 = _sub(source, "span", {"class": "lg-example-ref"})
    _sub(ref1, "sup").text = "1"
    if has_standalone_ipa:
        ref1.tail = ", mysterious smile and couldn’t help laughing"
    else:
        ref1.tail = " smile and couldn’t help laughing"
    ref2 = _sub(source, "span", {"class": "lg-example-ref"})
    _sub(ref2, "sup").text = "2"
    ref2.tail = "."

    tr = _sub(unit, "p", {"class": "lg-tr", "lang": language, _XML_LANG: language})
    if has_standalone_ipa:
        tr.text = (
            "Она подняла взгляд со слабой, загадочной улыбкой и не смогла удержаться от смеха."
        )
    else:
        tr.text = "Она подняла взгляд со слабой улыбкой и не смогла удержаться от смеха."

    notes = _sub(
        unit,
        "ol",
        {"class": "lg-notes", **_lang_attrs(language)},
    )
    item1 = _sub(notes, "li", {"id": "lg-legend-ex1"})
    num1 = _sub(item1, "span", {"class": "lg-num"})
    num1.text = "1"
    num1.tail = " "
    term1 = _sub(item1, "span", {"class": "lg-term", **_lang_attrs(source_language)})
    term1.text = "faint"
    term1.tail = " — "
    _sub(item1, "span", {"class": "lg-note-body"}).text = "слабый, едва заметный"

    item2 = _sub(notes, "li", {"id": "lg-legend-ex2"})
    num2 = _sub(item2, "span", {"class": "lg-num"})
    num2.text = "2"
    num2.tail = " "
    _sub(item2, "span", {"class": "lg-note-body"}).text = (
        "Конструкция «couldn’t help + -ing» означает «не могла удержаться от того, чтобы…»."
    )

    if has_standalone_ipa:
        aux_notes = _sub(
            unit,
            "ul",
            {"class": "lg-notes-aux", **_lang_attrs(language)},
        )
        group_item = _sub(aux_notes, "li", {"class": "lg-note-plain lg-ipa-group"})
        ipa_item = _sub(
            group_item, "span", {"class": "lg-ipa-item", "id": "lg-legend-ex-ipa"}
        )
        ipa_term = _sub(
            ipa_item, "span", {"class": "lg-term", **_lang_attrs(source_language)}
        )
        ipa_term.text = _LEGEND_EXAMPLE_WORD
        ipa_term.tail = " "
        ipa_pron = _sub(ipa_item, "span", {"class": "lg-ipa"})
        ipa_pron.text = example_ipa
        ipa_pron.tail = " — "
        _sub(ipa_item, "span", {"class": "lg-ipa-gloss"}).text = _LEGEND_EXAMPLE_GLOSS

    if has_speakers:
        _append_speaker_legend_example(
            section,
            language=language,
            source_language=source_language,
        )


def _append_speaker_legend_example(
    section: etree._Element,
    *,
    language: str,
    source_language: str,
) -> None:
    """Append a compact untranslated dialogue mini-unit illustrating speaker attribution."""
    speaker_unit = _sub(section, "div", {"class": "lg-unit lg-end"})
    _sub(
        speaker_unit,
        "p",
        {"class": "lg-src", **_lang_attrs(source_language)},
    ).text = "‘Are you ready?’"
    speaker_notes = _sub(
        speaker_unit,
        "ul",
        {"class": "lg-notes-aux", **_lang_attrs(language)},
    )
    speaker_item = _sub(speaker_notes, "li", {"class": "lg-note-plain"})
    _sub(speaker_item, "span", {"class": "lg-note-body"}).text = "Говорит Анна"


def ipa_key_document(
    symbols: Sequence[IpaSymbol],
    *,
    language: str,
    example_language: str,
    stylesheet: str,
    ipa_variants: frozenset[str] = frozenset(),
) -> etree._Element:
    """Grouped IPA table containing only the given signs, variant-clean for UK/US books."""
    root = _xhtml_document(title=IPA_KEY_TITLE, language=language, stylesheet=stylesheet)
    body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
    section = _sub(
        body,
        "section",
        {"id": "ipa-key", "class": "lg-sec lg-newpage", **_lang_attrs(language)},
    )
    _sub(section, "h1").text = IPA_KEY_TITLE
    _sub(section, "p").text = _IPA_INTRO
    active_variants = {
        item.strip().lower() for item in ipa_variants if item and item.strip()
    }
    if active_variants == {"uk"}:
        _sub(section, "p").text = _IPA_UK_NON_RHOTIC_NOTE
    table = _sub(section, "table", {"class": "lg-key"})
    head = _sub(_sub(table, "thead"), "tr")
    for label in ("Знак", "Пример", "Как звучит"):
        _sub(head, "th").text = label
    rows = _sub(table, "tbody")
    known_groups = {group_id for group_id, _ in IPA_GROUP_LABELS}
    grouped: dict[str, list[IpaSymbol]] = {group_id: [] for group_id, _ in IPA_GROUP_LABELS}
    other_items: list[IpaSymbol] = []
    for item in symbols:
        group_id = item.group or _GROUP_BY_SYMBOL.get(item.symbol, "")
        if group_id in known_groups:
            grouped[group_id].append(item)
        else:
            other_items.append(item)
    sections_to_render: list[tuple[str, Sequence[IpaSymbol]]] = [
        (group_label, grouped[group_id])
        for group_id, group_label in IPA_GROUP_LABELS
        if grouped[group_id]
    ]
    if other_items:
        sections_to_render.append((_IPA_FALLBACK_GROUP_LABEL, other_items))
    for group_label, items in sections_to_render:
        group_row = _sub(rows, "tr", {"class": "lg-key-group"})
        _sub(group_row, "th", {"colspan": "3"}).text = group_label
        for item in items:
            example, description = ipa_symbol_display(item, ipa_variants=ipa_variants)
            row = _sub(rows, "tr")
            _sub(row, "td").text = item.symbol
            _sub(row, "td", _lang_attrs(example_language)).text = example
            _sub(row, "td").text = description
    return root


def who_is_who_document(
    entries: Sequence[WhoEntry],
    *,
    language: str,
    source_language: str,
    stylesheet: str,
) -> etree._Element:
    """The book list, grouped only where the entry type changes."""
    root = _xhtml_document(title=WHO_IS_WHO_TITLE, language=language, stylesheet=stylesheet)
    body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
    section = _sub(
        body,
        "section",
        {"id": "who-is-who", "class": "lg-sec lg-newpage", **_lang_attrs(language)},
    )
    _sub(section, "h1").text = WHO_IS_WHO_TITLE
    _append_who_groups(
        section,
        entries,
        source_language=source_language,
        show_first_chapter=True,
        group_heading="h2",
    )
    return root


def append_who(
    parent: etree._Element,
    entries: Sequence[WhoEntry],
    *,
    source_language: str,
) -> None:
    """Chapter «Кто есть кто». An empty tuple adds nothing."""
    if not entries:
        return
    section = _sub(parent, "section", {"class": "lg-who"})
    _sub(section, "h3").text = "Кто есть кто"
    _append_who_groups(
        section,
        entries,
        source_language=source_language,
        show_first_chapter=False,
        group_heading="h4",
    )


def append_review(
    parent: etree._Element,
    entries: Sequence[ReviewEntry],
    *,
    source_language: str,
) -> None:
    """Chapter «Повторим». An empty tuple adds nothing."""
    if not entries:
        return
    section = _sub(parent, "section", {"class": "lg-review"})
    _sub(section, "h3").text = "Повторим"
    _sub(section, "p").text = _REVIEW_INTRO
    listing = _sub(section, "ul", {"class": "lg-entries"})
    for entry in entries:
        item = _sub(listing, "li")
        head = _sub(item, "span", {"class": "lg-head", **_lang_attrs(source_language)})
        head.text = entry.expression
        head.tail = f" — {entry.translation} "
        _sub(item, "span", {"class": "lg-src-ref"}).text = f"(гл. {_roman(entry.first_chapter)})"


def append_speech_guides(
    parent: etree._Element,
    guides: Sequence[SpeechGuide],
    *,
    source_language: str,
    language: str = "ru",
) -> None:
    """Chapter speech-style guide sections. An empty tuple adds nothing."""
    if not guides:
        return
    for guide in guides:
        if not guide.entries:
            continue
        section = _sub(
            parent,
            "section",
            {"class": "lg-speech-guide", **_lang_attrs(language)},
        )
        _sub(section, "h3").text = guide.title
        _sub(section, "p").text = guide.intro.strip() or _SPEECH_GUIDE_INTRO
        listing = _sub(section, "ul", {"class": "lg-entries"})
        for entry in guide.entries:
            item = _sub(listing, "li")
            head = _sub(item, "span", {"class": "lg-head", **_lang_attrs(source_language)})
            head.text = entry.form
            head.tail = " = "
            standard = _sub(item, "span", _lang_attrs(source_language))
            standard.text = entry.standard
            if entry.example:
                standard.tail = " ("
                example = _sub(item, "span", _lang_attrs(source_language))
                example.text = entry.example
                example.tail = ")"


def _append_who_groups(
    parent: etree._Element,
    entries: Sequence[WhoEntry],
    *,
    source_language: str,
    show_first_chapter: bool,
    group_heading: str,
) -> None:
    """Keep entry order. A heading appears when the type changes."""
    listing: etree._Element | None = None
    current: ConceptType | None = None
    for entry in entries:
        if entry.type != current:
            current = entry.type
            label = _GROUP_LABELS.get(entry.type)
            if label is not None:
                _sub(parent, group_heading).text = label
            listing = _sub(parent, "ul", {"class": "lg-entries"})
        assert listing is not None
        _append_who_entry(
            listing,
            entry,
            source_language=source_language,
            show_first_chapter=show_first_chapter,
        )


def _append_who_entry(
    parent: etree._Element,
    entry: WhoEntry,
    *,
    source_language: str,
    show_first_chapter: bool,
) -> None:
    item = _sub(parent, "li")
    head = _sub(item, "span", {"class": "lg-head", **_lang_attrs(source_language)})
    head.text = entry.source
    tail = f" — {entry.translation}."
    if entry.description.strip():
        tail += f" {entry.description.strip()}"
    head.tail = tail
    if show_first_chapter:
        head.tail += " "
        reference = _sub(item, "span", {"class": "lg-src-ref"})
        reference.text = f"Впервые в гл. {_roman(entry.first_chapter)}."


def _roman(number: int) -> str:
    """Content-chapter number as a Roman numeral. Non-positive numbers stay decimal."""
    if number <= 0:
        return str(number)
    remaining = number
    glyphs: list[str] = []
    for value, glyph in _ROMAN:
        while remaining >= value:
            glyphs.append(glyph)
            remaining -= value
    return "".join(glyphs)
