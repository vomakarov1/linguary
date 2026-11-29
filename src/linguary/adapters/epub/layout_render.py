"""Reading units inside an EPUB chapter.

One unit is a slice of the source block, its translation, and its notes.
The writer passes units from ``request.layout`` and does not build them here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.inline import local_name
from linguary.adapters.epub.splitting import segment_text
from linguary.adapters.epub.writer import (
    _EPUB_NAMESPACE,
    _SectionState,
    _anchors,
    _append_range,
    _append_text,
    _element,
    _nestable,
    _sub,
    _target_attributes,
    _unique_id,
)
from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.units import LayoutUnit, NumberedNote
from linguary.domain import (
    BlockType,
    DocumentBlock,
    InlineAnnotation,
    build_language_note_id,
    translation_segments,
)

_REFERENCE_COLON = "Языковая справка:"
_REFERENCE = "Языковая справка"
_UNPREPARED = "Помощь пока не подготовлена."
_UNPREPARED_BARE = "Помощь пока не подготовлена"
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_LONG_UNIT_CHAR_LIMIT = 450
_LONG_UNIT_MIN_SENTENCES = 4


def render_cover_image(
    host: etree._Element,
    block: DocumentBlock,
    *,
    state: _SectionState,
) -> None:
    """Render a standalone cover image inside ``div.lg-cover`` without reading-unit chrome."""
    cover = _sub(host, "div", {"class": "lg-cover"})
    _place_anchors(cover, block, state)
    _sub(
        cover,
        "img",
        {
            "src": block.attributes.get("src", ""),
            "alt": block.attributes.get("alt", ""),
        },
    )


def _is_long_unit(block: DocumentBlock, unit: LayoutUnit) -> bool:
    """Whether a translated reading unit is tall enough to allow internal page breaks."""
    if unit.translation is None or not unit.translation.strip():
        return False
    notes_chars = sum(
        len(part) for numbered in unit.notes for part in numbered.note.body
    )
    total_chars = (unit.end - unit.start) + len(unit.translation) + notes_chars
    if total_chars > _LONG_UNIT_CHAR_LIMIT:
        return True
    slice_text = block.text[unit.start : unit.end].strip()
    if not slice_text:
        return False
    sentences = {
        segment.sentence_index
        for segment in segment_text(slice_text, min_block_chars=0)
    }
    return len(sentences) >= _LONG_UNIT_MIN_SENTENCES


def source_only_unit(block: DocumentBlock) -> LayoutUnit:
    """One source span of the whole block, with no translation and no notes."""
    return LayoutUnit(
        block_id=block.id,
        start=0,
        end=len(block.text),
        translation=None,
        speaker=None,
        notes=(),
        continues=False,
        ends_paragraph=True,
        lines=block.type is BlockType.POEM,
    )


def render_verse_stanza(
    host: etree._Element,
    stanza: Sequence[tuple[DocumentBlock, LayoutUnit]],
    *,
    state: _SectionState,
    source_language: str,
    target_language: str,
) -> None:
    """Render a contiguous multi-block verse stanza as a single ``div.lg-unit.lg-poem``."""
    if not stanza:
        return
    if len(stanza) == 1:
        block, unit = stanza[0]
        render_unit(
            host,
            block,
            unit,
            state=state,
            source_language=source_language,
            target_language=target_language,
        )
        return

    classes = ["lg-unit", "lg-end", "lg-poem"]
    total_chars = sum(
        (unit.end - unit.start)
        + (len(unit.translation) if unit.translation else 0)
        + sum(len(part) for numbered in unit.notes for part in numbered.note.body)
        for _block, unit in stanza
    )
    if total_chars > _LONG_UNIT_CHAR_LIMIT:
        classes.append("lg-unit-long")

    reading = _sub(host, "div", {"class": " ".join(classes)})
    for block, _unit in stanza:
        _place_anchors(reading, block, state)

    # Renumber notes sequentially 1..k across the stanza before placing markers.
    line_prepared: list[list[tuple[NumberedNote, tuple[str, ...], str]]] = [
        [] for _ in stanza
    ]
    all_prepared: list[tuple[NumberedNote, tuple[str, ...], str]] = []
    next_number = 0
    for line_index, (_block, unit) in enumerate(stanza):
        for numbered in unit.notes:
            body = _visible_body(numbered.note)
            if not (numbered.note.labels or numbered.note.term or numbered.note.ipa or body):
                continue
            if numbered.number is not None:
                next_number += 1
                renumbered = replace(numbered, number=next_number)
            else:
                renumbered = numbered
            state.notes += 1
            if state.number >= 1:
                candidate = build_language_note_id(
                    chapter_number=state.number, ordinal=state.notes
                )
            else:
                candidate = f"lg-n{state.notes}"
            note_id = _unique_id(candidate, state.used_ids)
            entry = (renumbered, body, note_id)
            line_prepared[line_index].append(entry)
            all_prepared.append(entry)

    source = _sub(reading, "p", {"class": "lg-src", "lang": source_language})
    for line_index, (block, unit) in enumerate(stanza):
        if line_index > 0:
            _sub(source, "br")
        temp = _element("p")
        _append_replaced_content(temp, block, unit)
        _append_range(
            temp,
            block.text,
            _clipped(block.inline_annotations, unit.start, unit.end),
            start=unit.start,
            end=unit.end,
            state=state,
        )
        _insert_markers(temp, unit, line_prepared[line_index])
        if temp.text:
            if len(source):
                source[-1].tail = (source[-1].tail or "") + temp.text
            else:
                source.text = (source.text or "") + temp.text
        for child in list(temp):
            source.append(child)

    translated_lines = [
        (block, unit)
        for block, unit in stanza
        if unit.translation and unit.translation.strip()
    ]
    if translated_lines:
        paragraph = _sub(
            reading, "p", {"class": "lg-tr", "lang": target_language}
        )
        for line_index, (block, unit) in enumerate(translated_lines):
            if line_index > 0:
                _sub(paragraph, "br")
            assert unit.translation is not None
            for segment in translation_segments(unit.translation, block):
                if isinstance(segment, str):
                    _append_text(paragraph, segment)
                    continue
                link = _sub(paragraph, "a", _target_attributes(segment, state))
                link.text = block.text[segment.start : segment.end]

    if all_prepared:
        _append_notes(
            reading,
            all_prepared,
            source_language=source_language,
            target_language=target_language,
        )


def render_unit(
    host: etree._Element,
    block: DocumentBlock,
    unit: LayoutUnit,
    *,
    state: _SectionState,
    source_language: str,
    target_language: str,
) -> None:
    """Append one reading unit to ``host``."""
    classes = ["lg-unit"]
    if unit.continues:
        classes.append("lg-cont")
    if unit.ends_paragraph:
        classes.append("lg-end")
    if unit.lines:
        classes.append("lg-poem")
    if _is_long_unit(block, unit):
        classes.append("lg-unit-long")
    reading = _sub(host, "div", {"class": " ".join(classes)})
    heading = block.type is BlockType.HEADING
    if not heading and not unit.continues:
        _place_anchors(reading, block, state)
    source_attributes = {"lang": source_language}
    if not heading:
        source_attributes["class"] = "lg-src"
    source = _sub(reading, _source_tag(block), source_attributes)
    _append_replaced_content(source, block, unit)
    _append_range(
        source,
        block.text,
        _clipped(block.inline_annotations, unit.start, unit.end),
        start=unit.start,
        end=unit.end,
        state=state,
    )
    prepared = _prepare_notes(unit, state)
    _insert_markers(source, unit, prepared)
    if heading and not unit.continues:
        _place_anchors(source, block, state)
    if unit.translation and unit.translation.strip():
        _append_translation(
            reading, block, unit, state=state, target_language=target_language
        )
    if prepared:
        _append_notes(
            reading,
            prepared,
            source_language=source_language,
            target_language=target_language,
        )


def _source_tag(block: DocumentBlock) -> str:
    """Source element. A heading keeps h1–h6, and an unknown level is h2."""
    if block.type is not BlockType.HEADING:
        return "p"
    tag = block.attributes.get("tag", "")
    return tag if tag in _HEADING_TAGS else "h2"


def _place_anchors(
    reading: etree._Element, block: DocumentBlock, state: _SectionState
) -> None:
    """First unused anchor becomes this element's id. The rest are empty spans."""
    pending = [
        anchor
        for anchor in _anchors(block)
        if anchor and anchor not in state.used_ids
    ]
    if not pending:
        return
    if reading.get("id") is None:
        reading.set("id", pending[0])
        state.used_ids.add(pending[0])
        pending = pending[1:]
    for anchor in pending:
        _sub(reading, "span", {"id": anchor})
        state.used_ids.add(anchor)


def _append_replaced_content(
    source: etree._Element, block: DocumentBlock, unit: LayoutUnit
) -> None:
    """Images and page breaks travel with the first unit of the block."""
    if unit.continues:
        return
    if block.type is BlockType.IMAGE:
        _sub(
            source,
            "img",
            {
                "src": block.attributes.get("src", ""),
                "alt": block.attributes.get("alt", ""),
            },
        )
    elif block.type is BlockType.PAGE_BREAK:
        _sub(source, "span", {f"{{{_EPUB_NAMESPACE}}}type": "pagebreak"})


def _clipped(
    annotations: Sequence[InlineAnnotation], start: int, end: int
) -> tuple[InlineAnnotation, ...]:
    """Annotations overlapping ``[start, end)``, clipped to that slice."""
    kept: list[InlineAnnotation] = []
    for annotation in annotations:
        left = max(annotation.start, start)
        right = min(annotation.end, end)
        if right <= left:
            continue
        if left == annotation.start and right == annotation.end:
            kept.append(annotation)
        else:
            kept.append(replace(annotation, start=left, end=right))
    return _nestable(tuple(kept))


def _prepare_notes(
    unit: LayoutUnit, state: _SectionState
) -> tuple[tuple[NumberedNote, tuple[str, ...], str], ...]:
    """Visible notes in unit order, each with a document id."""
    prepared: list[tuple[NumberedNote, tuple[str, ...], str]] = []
    for numbered in unit.notes:
        body = _visible_body(numbered.note)
        if not (numbered.note.labels or numbered.note.term or numbered.note.ipa or body):
            continue
        state.notes += 1
        if state.number >= 1:
            candidate = build_language_note_id(
                chapter_number=state.number, ordinal=state.notes
            )
        else:
            candidate = f"lg-n{state.notes}"
        prepared.append(
            (numbered, body, _unique_id(candidate, state.used_ids))
        )
    return tuple(prepared)


def _visible_body(note: LayoutNote) -> tuple[str, ...]:
    """Note text without a leading reference prefix or an unprepared sentence."""
    pieces: list[str] = []
    for part in note.body:
        text = part.strip()
        while text.startswith(_REFERENCE_COLON) or text.startswith(_REFERENCE):
            if text.startswith(_REFERENCE_COLON):
                text = text[len(_REFERENCE_COLON) :].strip()
            else:
                text = text[len(_REFERENCE) :].strip()
        if text in {_UNPREPARED, _UNPREPARED_BARE}:
            continue
        if text:
            pieces.append(text)
    return tuple(pieces)


def _append_translation(
    reading: etree._Element,
    block: DocumentBlock,
    unit: LayoutUnit,
    *,
    state: _SectionState,
    target_language: str,
) -> None:
    """Translation paragraph. The speaker name is not written into it."""
    paragraph = _sub(
        reading, "p", {"class": "lg-tr", "lang": target_language}
    )
    assert unit.translation is not None
    for segment in translation_segments(unit.translation, block):
        if isinstance(segment, str):
            _append_text(paragraph, segment)
            continue
        link = _sub(paragraph, "a", _target_attributes(segment, state))
        link.text = block.text[segment.start : segment.end]


def _append_notes(
    reading: etree._Element,
    prepared: Sequence[tuple[NumberedNote, tuple[str, ...], str]],
    *,
    source_language: str,
    target_language: str,
) -> None:
    """One list: number, kind labels, term, pronunciation, then the text."""
    listing = _sub(
        reading, "ol", {"class": "lg-notes", "lang": target_language}
    )
    for numbered, body, note_id in prepared:
        attrs = {"id": note_id}
        if numbered.number is None:
            attrs["class"] = "lg-note-plain"
        item = _sub(listing, "li", attrs)
        note = numbered.note
        if numbered.number is not None:
            number = _sub(item, "span", {"class": "lg-num"})
            number.text = str(numbered.number)
            number.tail = " "
        for label in note.labels:
            kind = _sub(item, "span", {"class": "lg-kind"})
            kind.text = label
            kind.tail = " "
        has_ipa_form = bool(
            note.term
            and note.ipa
            and note.ipa_form
            and note.ipa_form.strip().casefold() != note.term.strip().casefold()
        )
        if note.term:
            term = _sub(item, "span", {"class": "lg-term", "lang": source_language})
            term.text = note.term
            if has_ipa_form:
                term.tail = " ("
            else:
                term.tail = " " if note.ipa or not body else " — "
        if note.ipa:
            if has_ipa_form:
                ipa_form_el = _sub(
                    item, "span", {"class": "lg-ipa-form", "lang": source_language}
                )
                ipa_form_el.text = note.ipa_form
                ipa_form_el.tail = " "
            pronunciation = _sub(item, "span", {"class": "lg-ipa"})
            pronunciation.text = _slashed(note.ipa)
            if has_ipa_form:
                if body:
                    pronunciation.tail = (
                        f") ({note.variant.upper()}) — " if note.variant else ") — "
                    )
                else:
                    pronunciation.tail = (
                        f") ({note.variant.upper()})" if note.variant else ")"
                    )
            elif note.term and body:
                pronunciation.tail = (
                    f" ({note.variant.upper()}) — " if note.variant else " — "
                )
            else:
                pronunciation.tail = (
                    f" ({note.variant.upper()})" if note.variant else " "
                )
        previous: etree._Element | None = None
        for piece in body:
            paragraph = _sub(item, "p")
            _append_text(paragraph, piece)
            if previous is not None:
                previous.tail = " — "
            previous = paragraph


def _slashed(ipa: str) -> str:
    """IPA wrapped in slashes once."""
    text = ipa.strip()
    if len(text) >= 2 and text.startswith("/") and text.endswith("/"):
        return text
    return f"/{text.strip('/')}/"


def _insert_markers(
    source: etree._Element,
    unit: LayoutUnit,
    prepared: Sequence[tuple[NumberedNote, tuple[str, ...], str]],
) -> None:
    """Digit links after each numbered marker that falls inside this slice."""
    grouped: dict[int, list[tuple[int, int, str, bool]]] = {}
    for index, (numbered, _, note_id) in enumerate(prepared):
        number = numbered.number
        if number is None or numbered.note.marker_end is None:
            continue
        offset = numbered.note.marker_end
        if unit.start < offset <= unit.end:
            grouped.setdefault(offset, []).append(
                (index, number, note_id, numbered.note.is_standalone_ipa)
            )
    for offset in sorted(grouped, reverse=True):
        group = tuple(
            (number, note_id, is_standalone_ipa)
            for _, number, note_id, is_standalone_ipa in sorted(
                grouped[offset], key=lambda item: item[0]
            )
        )
        _insert_marker_group(source, offset - unit.start, group)
    _separate_adjacent_markers(source)


def _marker_link(
    number: int, note_id: str, *, is_standalone_ipa: bool = False
) -> etree._Element:
    """Build one footnote reference link ``<a class="lg-ref[ lg-ref-ipa]"><sup>N</sup></a>``."""
    css_class = "lg-ref lg-ref-ipa" if is_standalone_ipa else "lg-ref"
    link = _element("a", {"class": css_class, "href": f"#{note_id}"})
    _sub(link, "sup").text = str(number)
    return link


def _marker_separator() -> etree._Element:
    """Build separator ``<sup class="lg-ref-sep">,</sup>`` between adjacent markers."""
    sep = _element("sup", {"class": "lg-ref-sep"})
    sep.text = ","
    return sep


def _insert_marker_group(
    source: etree._Element,
    position: int,
    group: Sequence[tuple[int, str, bool]],
) -> None:
    """Place a group of ``a.lg-ref`` links at ``position`` without nesting inside a link."""
    if not group:
        return
    links = [
        _marker_link(number, note_id, is_standalone_ipa=is_standalone_ipa)
        for number, note_id, is_standalone_ipa in group
    ]
    slots, length = _text_slots(source)
    if position >= length:
        for link in links:
            source.append(link)
        return
    for node, is_tail, lower, upper in slots:
        if position != lower and not lower < position <= upper:
            continue
        anchor = _enclosing_anchor(node, is_tail, source)
        if anchor is not None:
            tail = anchor.tail or None
            anchor.tail = None
            prev = anchor
            for link in links:
                prev.addnext(link)
                prev = link
            links[-1].tail = tail
            return
        _split_insert_group(node, is_tail, position - lower, links)
        return
    for link in links:
        source.append(link)


def _is_ref_link(node: etree._Element) -> bool:
    return local_name(node) == "a" and "lg-ref" in (node.get("class") or "").split()


def _ends_with_ref_link(node: etree._Element) -> bool:
    if _is_ref_link(node):
        return True
    if len(node) == 0:
        return False
    last = node[-1]
    return not last.tail and _ends_with_ref_link(last)


def _starts_with_ref_link(node: etree._Element) -> bool:
    if _is_ref_link(node):
        return True
    if node.text or len(node) == 0:
        return False
    return _starts_with_ref_link(node[0])


def _separate_adjacent_markers(element: etree._Element) -> None:
    """Insert ``<sup class="lg-ref-sep">,</sup>`` between adjacent ``a.lg-ref`` markers."""
    for child in list(element):
        if not _is_marker(child):
            _separate_adjacent_markers(child)
        if child.tail:
            continue
        nxt = child.getnext()
        if nxt is None:
            continue
        if _ends_with_ref_link(child) and _starts_with_ref_link(nxt):
            child.addnext(_marker_separator())


def _split_insert_group(
    node: etree._Element,
    is_tail: bool,
    offset: int,
    links: Sequence[etree._Element],
) -> None:
    """Insert ``links`` in order after ``offset`` characters of this text slot."""
    if not links:
        return
    value = (node.tail if is_tail else node.text) or ""
    before, rest = value[:offset], value[offset:]
    if is_tail:
        node.tail = before or None
        prev = node
        for link in links:
            prev.addnext(link)
            prev = link
        links[-1].tail = rest or None
        return
    node.text = before or None
    for index, link in enumerate(links):
        node.insert(index, link)
    links[-1].tail = rest or None


def _enclosing_anchor(
    node: etree._Element, is_tail: bool, root: etree._Element
) -> etree._Element | None:
    """Outermost link that contains this slot, if the slot is inside one."""
    cursor = node.getparent() if is_tail else node
    found: etree._Element | None = None
    while cursor is not None and cursor is not root:
        if local_name(cursor) == "a":
            found = cursor
        cursor = cursor.getparent()
    return found


def _text_slots(
    element: etree._Element,
) -> tuple[list[tuple[etree._Element, bool, int, int]], int]:
    """Text ranges in source order. A line break counts as one character.

    Marker digits are not part of the source, so an existing ``a.lg-ref`` is skipped.
    """
    slots: list[tuple[etree._Element, bool, int, int]] = []
    position = 0

    def collect(node: etree._Element) -> None:
        nonlocal position
        if node is not element and _is_marker(node):
            return
        if node.text:
            slots.append((node, False, position, position + len(node.text)))
            position += len(node.text)
        for child in list(node):
            if _is_marker(child):
                if child.tail:
                    slots.append((child, True, position, position + len(child.tail)))
                    position += len(child.tail)
                continue
            if local_name(child) == "br":
                position += 1
            else:
                collect(child)
            if child.tail:
                slots.append((child, True, position, position + len(child.tail)))
                position += len(child.tail)

    collect(element)
    return slots, position


def _is_marker(node: etree._Element) -> bool:
    classes = (node.get("class") or "").split()
    return "lg-ref" in classes or "lg-ref-sep" in classes
