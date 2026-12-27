"""XHTML for the legend, the IPA key, who-is-who, and pronunciation sources.

The writer places these documents. The lines, signs, and entries are already
on the layout. An empty tuple is not a document.
"""

from __future__ import annotations

from collections.abc import Sequence
import re

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.pronunciation_notices import (
    IPA_KEY_LINK_LABEL,
    format_epub_pronunciation_notices,
    sources_ipa_key_href,
)
from linguary.adapters.epub.writer import _XHTML_NAMESPACE, _sub, _xhtml_document
from linguary.application.layout.ipa_reference import (
    IPA_GROUP_LABELS,
    IpaSymbol,
    _GROUP_BY_SYMBOL,
    ipa_symbol_display,
)
from linguary.application.layout.review import ReviewEntry
from linguary.application.layout.who_is_who import WhoEntry
from linguary.domain import ConceptType

LEGEND_TITLE = "Как устроена эта книга"
IPA_KEY_TITLE = "Ключ к транскрипции"
WHO_IS_WHO_TITLE = "Кто есть кто"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_LEGEND_BACKREF_NOTE = (
    "В длинных абзацах рядом с примечанием стоит стрелка ↩ — "
    "она возвращает к отмеченному месту в тексте."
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
_IPA_STANDALONE_NOTE = (
    "Курсивная подчёркнутая буква после слова (a, b, c…) — подсказка только произношения "
    "(без перевода); такие слова собраны в строке «Произношение:» под абзацем."
)
_IPA_FALLBACK_GROUP_LABEL = "Прочие знаки"
_PRONUNCIATION_SOURCES_LINK_LABEL = "Источники транскрипций и лицензии"
_PRONUNCIATION_SOURCES_INTRO = (
    "Сведения об источнике добавленных транскрипций и условия использования словарных данных."
)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_COMMENT_PREFIX_RE = re.compile(r"^\s*# ?")
_BARE_URL_RE = re.compile(r"https?://[^\s<>()]+")
_INLINE_MARKDOWN_RE = re.compile(
    r"`(?P<code>[^`\n]+)`"
    r"|\[(?P<label>[^\]]+)\]\((?P<link_url>https?://[^\s)]+)\)"
    r"|(?P<url>https?://[^\s<>()]+)"
)
_LICENSE_START_PREFIXES = (
    "the mit license",
    "gnu general public license",
    "copyright (c)",
    "# copyright",
)
_REVIEW_INTRO = (
    "Эти слова уже объяснялись и снова встретятся в главе. "
    "В тексте главы примечания к ним не повторяются."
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
    ipa_key_href: str | None = None,
    source_language: str | None = None,
    include_example: bool = False,
    english_help: bool = False,
    has_translation: bool = True,
    has_notes: bool = False,
    has_standalone_ipa: bool = False,
    has_speakers: bool = False,
) -> etree._Element:
    """One paragraph per legend sentence. The key phrase is a link only when given."""
    root = _xhtml_document(title=LEGEND_TITLE, language=language, stylesheet=stylesheet)
    body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
    section = _sub(
        body,
        "section",
        {"id": "legend", "class": "lg-sec lg-newpage", **_lang_attrs(language)},
    )
    _sub(section, "h1").text = LEGEND_TITLE
    for line in lines:
        _append_legend_line(section, line, ipa_key_href)
    if has_notes and not any("↩" in line for line in lines):
        _sub(section, "p").text = _LEGEND_BACKREF_NOTE
    if include_example and source_language == "en":
        if english_help and not has_translation:
            _append_english_help_legend_example(
                section,
                language=language,
                source_language=source_language,
                has_standalone_ipa=has_standalone_ipa,
                has_speakers=has_speakers,
            )
        else:
            _append_english_legend_example(
                section,
                language=language,
                source_language=source_language,
                has_standalone_ipa=has_standalone_ipa,
                has_speakers=has_speakers,
            )
    return root


def _append_english_help_legend_example(
    section: etree._Element,
    *,
    language: str,
    source_language: str,
    has_standalone_ipa: bool = False,
    has_speakers: bool = False,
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
        ref1.tail = ", mysterious"
        ref_ipa = _sub(source, "span", {"class": "lg-example-ref lg-example-ref-ipa"})
        _sub(ref_ipa, "sup").text = "a"
        ref_ipa.tail = " smile and couldn’t help laughing"
    else:
        ref1.tail = " smile and couldn’t help laughing"
    ref2 = _sub(source, "span", {"class": "lg-example-ref"})
    _sub(ref2, "sup").text = "2"
    ref2.tail = "."

    notes = _sub(
        unit,
        "ol",
        {"class": "lg-notes", "lang": language, _XML_LANG: language},
    )
    item1 = _sub(notes, "li", {"id": "lg-legend-ex1"})
    num1 = _sub(item1, "span", {"class": "lg-num"})
    num1.text = "1"
    num1.tail = " "
    _sub(
        item1,
        "p",
        {"lang": source_language, _XML_LANG: source_language},
    ).text = "weak, soft, hard to see"

    item2 = _sub(notes, "li", {"id": "lg-legend-ex2"})
    num2 = _sub(item2, "span", {"class": "lg-num"})
    num2.text = "2"
    num2.tail = " "
    _sub(
        item2,
        "p",
        {"lang": source_language, _XML_LANG: source_language},
    ).text = "She could not stop herself from laughing."

    if has_standalone_ipa:
        group_item = _sub(notes, "li", {"class": "lg-note-plain lg-ipa-group"})
        kind = _sub(group_item, "span", {"class": "lg-kind"})
        kind.text = "Произношение:"
        kind.tail = " "
        ipa_item = _sub(
            group_item, "span", {"class": "lg-ipa-item", "id": "lg-legend-ex-ipa"}
        )
        ipa_num = _sub(ipa_item, "span", {"class": "lg-num"})
        ipa_num.text = "a"
        ipa_num.tail = " "
        ipa_term = _sub(
            ipa_item, "span", {"class": "lg-term", **_lang_attrs(source_language)}
        )
        ipa_term.text = "mysterious"
        ipa_term.tail = " "
        _sub(ipa_item, "span", {"class": "lg-ipa"}).text = "/mɪˈstɪərɪəs/"

    if has_speakers:
        speaker_item = _sub(notes, "li", {"class": "lg-note-plain"})
        _sub(speaker_item, "p").text = "Говорит Анна"


def _append_english_legend_example(
    section: etree._Element,
    *,
    language: str,
    source_language: str,
    has_standalone_ipa: bool = False,
    has_speakers: bool = False,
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
        ref1.tail = ", mysterious"
        ref_ipa = _sub(source, "span", {"class": "lg-example-ref lg-example-ref-ipa"})
        _sub(ref_ipa, "sup").text = "a"
        ref_ipa.tail = " smile and couldn’t help laughing"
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
        {"class": "lg-notes", "lang": language, _XML_LANG: language},
    )
    item1 = _sub(notes, "li", {"id": "lg-legend-ex1"})
    num1 = _sub(item1, "span", {"class": "lg-num"})
    num1.text = "1"
    num1.tail = " "
    term1 = _sub(item1, "span", {"class": "lg-term", **_lang_attrs(source_language)})
    term1.text = "faint"
    term1.tail = " — "
    _sub(item1, "p").text = "слабый, едва заметный"

    item2 = _sub(notes, "li", {"id": "lg-legend-ex2"})
    num2 = _sub(item2, "span", {"class": "lg-num"})
    num2.text = "2"
    num2.tail = " "
    _sub(item2, "p").text = (
        "Конструкция «couldn’t help + -ing» означает «не могла удержаться от того, чтобы…»."
    )

    if has_standalone_ipa:
        group_item = _sub(notes, "li", {"class": "lg-note-plain lg-ipa-group"})
        kind = _sub(group_item, "span", {"class": "lg-kind"})
        kind.text = "Произношение:"
        kind.tail = " "
        ipa_item = _sub(
            group_item, "span", {"class": "lg-ipa-item", "id": "lg-legend-ex-ipa"}
        )
        ipa_num = _sub(ipa_item, "span", {"class": "lg-num"})
        ipa_num.text = "a"
        ipa_num.tail = " "
        ipa_term = _sub(
            ipa_item, "span", {"class": "lg-term", **_lang_attrs(source_language)}
        )
        ipa_term.text = "mysterious"
        ipa_term.tail = " "
        _sub(ipa_item, "span", {"class": "lg-ipa"}).text = "/mɪˈstɪərɪəs/"

    if has_speakers:
        speaker_item = _sub(notes, "li", {"class": "lg-note-plain"})
        _sub(speaker_item, "p").text = "Говорит Анна"


def ipa_key_document(
    symbols: Sequence[IpaSymbol],
    *,
    language: str,
    example_language: str,
    stylesheet: str,
    sources_href: str | None = None,
    has_standalone_ipa: bool = True,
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
    if has_standalone_ipa:
        _sub(section, "p").text = _IPA_STANDALONE_NOTE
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
    link_href = sources_ipa_key_href(sources_href)
    if link_href is not None:
        paragraph = _sub(section, "p")
        link = _sub(paragraph, "a", {"href": link_href})
        link.text = _PRONUNCIATION_SOURCES_LINK_LABEL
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


def pronunciation_sources_document(
    notices_text: str,
    *,
    title: str,
    language: str,
    stylesheet: str,
    provenance_href: str,
    ipa_key_href: str | None = None,
) -> etree._Element:
    """Render verified pronunciation notices and licenses as semantic XHTML without <pre>."""
    root = _xhtml_document(title=title, language=language, stylesheet=stylesheet)
    root.set(_XML_LANG, language)
    body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
    assert body is not None
    section = _sub(
        body,
        "section",
        {
            "id": "pronunciation-sources",
            "class": "lg-sec lg-newpage linguary-pronunciation-sources",
            **_lang_attrs(language),
        },
    )
    _sub(section, "h1").text = title
    _sub(section, "p").text = _PRONUNCIATION_SOURCES_INTRO
    link_href = sources_ipa_key_href(ipa_key_href)
    if link_href is not None:
        paragraph = _sub(section, "p")
        link = _sub(paragraph, "a", {"href": link_href})
        link.text = IPA_KEY_LINK_LABEL
    provenance_para = _sub(section, "p")
    provenance_para.text = "Использованные транскрипции (JSON): "
    _sub(provenance_para, "code").text = provenance_href
    _append_notice_blocks(section, format_epub_pronunciation_notices(notices_text))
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


def _append_legend_line(parent: etree._Element, line: str, ipa_key_href: str | None) -> None:
    paragraph = _sub(parent, "p")
    if not ipa_key_href or IPA_KEY_LINK_LABEL not in line:
        paragraph.text = line
        return
    before, _, after = line.partition(IPA_KEY_LINK_LABEL)
    if before:
        paragraph.text = before
    link = _sub(paragraph, "a", {"href": ipa_key_href})
    link.text = IPA_KEY_LINK_LABEL
    link.tail = after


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


def _append_notice_blocks(section: etree._Element, notices_text: str) -> None:
    """Parse NOTICE.md + LICENSES.txt text into headings, lists, paragraphs, and license divs."""
    lines = notices_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    total = len(lines)
    index = 0
    license_div: etree._Element | None = None

    while index < total:
        if not lines[index].strip():
            index += 1
            continue

        if _is_comment_license_start(lines, index):
            comment_lines: list[str] = []
            while index < total and lines[index].lstrip().startswith("#"):
                comment_lines.append(lines[index])
                index += 1
            if license_div is None:
                license_div = _open_license_div(section)
            _append_commented_license_paragraphs(license_div, comment_lines)
            continue

        heading_match = _HEADING_RE.match(lines[index].strip())
        if heading_match is not None:
            license_div = None
            level = len(heading_match.group(1))
            tag = f"h{min(level + 1, 4)}"
            heading = _sub(section, tag)
            _append_inline(heading, heading_match.group(2), allow_markdown=True)
            index += 1
            continue

        if lines[index].lstrip().startswith("- "):
            license_div = None
            listing = _sub(section, "ul")
            while index < total and lines[index].strip():
                if not lines[index].lstrip().startswith("- "):
                    break
                item_lines = [lines[index].lstrip()[2:].strip()]
                index += 1
                while (
                    index < total
                    and lines[index].strip()
                    and not lines[index].lstrip().startswith("- ")
                    and not _is_comment_license_start(lines, index)
                    and _HEADING_RE.match(lines[index].strip()) is None
                ):
                    item_lines.append(lines[index].strip())
                    index += 1
                item = _sub(listing, "li")
                _append_inline(item, _fold_lines(item_lines), allow_markdown=True)
            continue

        para_lines: list[str] = []
        while (
            index < total
            and lines[index].strip()
            and not lines[index].lstrip().startswith("- ")
            and not _is_comment_license_start(lines, index)
            and _HEADING_RE.match(lines[index].strip()) is None
        ):
            para_lines.append(lines[index])
            index += 1

        folded = _fold_lines(para_lines)
        if _is_english_license_start(folded) or (
            license_div is not None and not _has_cyrillic(folded)
        ):
            if license_div is None:
                license_div = _open_license_div(section)
            paragraph = _sub(license_div, "p")
            _append_inline(paragraph, folded, allow_markdown=False)
        else:
            license_div = None
            paragraph = _sub(section, "p")
            _append_inline(paragraph, folded, allow_markdown=True)


def _open_license_div(section: etree._Element) -> etree._Element:
    return _sub(
        section,
        "div",
        {"class": "lg-license", "lang": "en", _XML_LANG: "en"},
    )


def _is_comment_license_start(lines: Sequence[str], index: int) -> bool:
    stripped = lines[index].lstrip()
    if not stripped.startswith("#") or stripped.startswith("##"):
        return False
    if stripped.casefold().startswith("# copyright") or stripped == "#":
        return True
    if _has_cyrillic(stripped):
        return False
    return (
        index + 1 < len(lines)
        and lines[index + 1].lstrip().startswith("#")
        and not lines[index + 1].lstrip().startswith("##")
    )


def _append_commented_license_paragraphs(
    container: etree._Element,
    raw_lines: Sequence[str],
) -> None:
    paragraph_lines: list[str] = []
    for raw in raw_lines:
        cleaned = _COMMENT_PREFIX_RE.sub("", raw).strip()
        if cleaned:
            paragraph_lines.append(cleaned)
        elif paragraph_lines:
            paragraph = _sub(container, "p")
            _append_inline(paragraph, _fold_lines(paragraph_lines), allow_markdown=False)
            paragraph_lines.clear()
    if paragraph_lines:
        paragraph = _sub(container, "p")
        _append_inline(paragraph, _fold_lines(paragraph_lines), allow_markdown=False)


def _is_english_license_start(text: str) -> bool:
    folded = text.lstrip().casefold()
    if folded.startswith(_LICENSE_START_PREFIXES):
        return True
    without_urls = _BARE_URL_RE.sub("", text).strip()
    if len(without_urls) <= 40 or _has_cyrillic(without_urls):
        return False
    letters = [ch for ch in without_urls if ch.isalpha()]
    if not letters:
        return False
    latin = sum(1 for ch in letters if ch.isascii() and ch.isalpha())
    return (latin / len(letters)) > 0.7


def _has_cyrillic(text: str) -> bool:
    return any("\u0400" <= ch <= "\u04ff" for ch in text)


def _fold_lines(lines: Sequence[str]) -> str:
    return " ".join(part for line in lines if (part := " ".join(line.split())))


def _append_inline(
    element: etree._Element,
    text: str,
    *,
    allow_markdown: bool,
) -> None:
    cursor = 0
    if not allow_markdown:
        for match in _BARE_URL_RE.finditer(text):
            _append_text(element, text[cursor : match.start()])
            url, trailing = _split_trailing_url_punctuation(match.group(0))
            _sub(element, "span", {"class": "lg-url"}).text = url
            _append_text(element, trailing)
            cursor = match.end()
        _append_text(element, text[cursor:])
        return

    for match in _INLINE_MARKDOWN_RE.finditer(text):
        _append_text(element, text[cursor : match.start()])
        code_text = match.group("code")
        label_text = match.group("label")
        if code_text is not None:
            _sub(element, "code").text = code_text
        elif label_text is not None:
            _append_text(element, f"{label_text} (")
            _sub(element, "span", {"class": "lg-url"}).text = match.group("link_url")
            _append_text(element, ")")
        else:
            url, trailing = _split_trailing_url_punctuation(match.group("url"))
            _sub(element, "span", {"class": "lg-url"}).text = url
            _append_text(element, trailing)
        cursor = match.end()
    _append_text(element, text[cursor:])


def _append_text(element: etree._Element, chunk: str) -> None:
    if not chunk:
        return
    if len(element):
        last = element[-1]
        last.tail = (last.tail or "") + chunk
    else:
        element.text = (element.text or "") + chunk


def _split_trailing_url_punctuation(raw: str) -> tuple[str, str]:
    trimmed = raw.rstrip(".,;:!?")
    return trimmed, raw[len(trimmed) :]
