"""Reading units inside an EPUB chapter.

One unit is a slice of the source block, its translation, and its notes.
The writer passes units from ``request.layout`` and does not build them here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
import re

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.inline import local_name
from linguary.adapters.epub.writer import (
    _EPUB_NAMESPACE,
    _XML_LANG,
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
from linguary.application.layout.sentences import (
    _WORD_BEFORE_APOSTROPHE_RE,
    _is_word_final_apostrophe_stem,
    _right_single_closers_ahead,
)
from linguary.application.layout.units import LayoutUnit, NumberedNote, ipa_marker_label
from linguary.domain import (
    BlockType,
    DocumentBlock,
    InlineAnnotation,
    build_language_note_id,
    translation_segments,
)
from linguary.domain.inline_markup import (
    strip_inline_italics,
    validate_inline_italics,
)

_REFERENCE_COLON = "Языковая справка:"
_REFERENCE = "Языковая справка"
_UNPREPARED = "Помощь пока не подготовлена."
_UNPREPARED_BARE = "Помощь пока не подготовлена"
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_LONG_UNIT_CHAR_LIMIT = 450
_VERSE_STANZA_MAX_LINES = 8
_VERSE_STANZA_MAX_CHARS = 900
_VERSE_STANZA_MIN_CHUNK_LINES = 3
_VERSE_STRONG_END_RE = re.compile(r"[.!?…:][’”\"')\]»]*$")
_VERSE_MEDIUM_END_RE = re.compile(r"[,;—–-][’”\"')\]»]*$")
_ITALIC_TAG_RE = re.compile(r"</?i>")
_OUTER_QUOTE_PAIRS: dict[str, str] = {"‘": "’", "“": "”", '"': '"', "'": "'"}


def _lang_attrs(lang: str) -> dict[str, str]:
    """Return both `lang` and `xml:lang` attributes for EPUB 3 XHTML compatibility."""
    return {"lang": lang, _XML_LANG: lang}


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
    """Whether a reading unit is tall enough to allow internal page breaks."""
    plain_translation = (
        strip_inline_italics(unit.translation)
        if unit.translation and unit.translation.strip()
        else ""
    )
    notes_chars = sum(
        len(numbered.note.term or "")
        + len(numbered.note.ipa or "")
        + sum(len(label) for label in numbered.note.labels)
        + sum(len(part) for part in numbered.note.body)
        for numbered in unit.notes
    )
    line_breaks = (
        block.text[unit.start : unit.end].count("\n") + plain_translation.count("\n")
    )
    visual_volume = (
        (unit.end - unit.start)
        + len(plain_translation)
        + notes_chars
        + 40 * len(unit.notes)
        + 45 * line_breaks
    )
    return visual_volume > _LONG_UNIT_CHAR_LIMIT


def _stanza_raw_chars(stanza: Sequence[tuple[DocumentBlock, LayoutUnit]]) -> int:
    return sum(
        (unit.end - unit.start)
        + (len(strip_inline_italics(unit.translation)) if unit.translation else 0)
        + sum(len(part) for numbered in unit.notes for part in numbered.note.body)
        for _block, unit in stanza
    )


def _stanza_visual_volume(chunk: Sequence[tuple[DocumentBlock, LayoutUnit]]) -> int:
    src_chars = sum(unit.end - unit.start for _block, unit in chunk)
    tr_lines = [
        strip_inline_italics(unit.translation)
        for _block, unit in chunk
        if unit.translation and unit.translation.strip()
    ]
    tr_chars = sum(len(text) for text in tr_lines)
    notes_count = sum(len(unit.notes) for _block, unit in chunk)
    notes_chars = sum(
        len(numbered.note.term or "")
        + len(numbered.note.ipa or "")
        + sum(len(label) for label in numbered.note.labels)
        + sum(len(part) for part in numbered.note.body)
        for _block, unit in chunk
        for numbered in unit.notes
    )
    line_breaks = (
        max(0, len(chunk) - 1)
        + sum(block.text[unit.start : unit.end].count("\n") for block, unit in chunk)
        + max(0, len(tr_lines) - 1)
        + sum(text.count("\n") for text in tr_lines)
    )
    return src_chars + tr_chars + notes_chars + 40 * notes_count + 45 * line_breaks


def _is_right_single_british_apostrophe(
    line: str,
    idx: int,
    *,
    single_depth: int,
    closers_ahead: int,
    has_cross_line_lookahead: bool,
) -> bool:
    """Return True if `line[idx]` (`’`) acts as an apostrophe rather than a closing quote."""
    next_ch = line[idx + 1] if idx + 1 < len(line) else ""
    if next_ch.isalnum():
        return True
    if idx == 0 or not line[idx - 1].isalnum():
        return False
    word_match = _WORD_BEFORE_APOSTROPHE_RE.search(line[:idx])
    if word_match is None or not _is_word_final_apostrophe_stem(word_match.group(1)):
        return False
    if single_depth == 0:
        return True
    if closers_ahead >= single_depth:
        return True
    return not has_cross_line_lookahead and single_depth == 1 and next_ch.isspace()


def _update_quote_state(
    line: str,
    state: dict[str, int],
    *,
    closers_ahead: Sequence[int] | None = None,
) -> None:
    length = len(line)
    has_cross_line = closers_ahead is not None
    ahead = closers_ahead if closers_ahead is not None else _right_single_closers_ahead(line)
    for idx, ch in enumerate(line):
        prev_ch = line[idx - 1] if idx > 0 else ""
        next_ch = line[idx + 1] if idx + 1 < length else ""
        if ch == "“":
            state["double_curly"] += 1
        elif ch == "”":
            state["double_curly"] = max(0, state["double_curly"] - 1)
        elif ch == "‘":
            state["single_curly"] += 1
        elif ch == "’":
            if not _is_right_single_british_apostrophe(
                line,
                idx,
                single_depth=state["single_curly"],
                closers_ahead=ahead[idx],
                has_cross_line_lookahead=has_cross_line,
            ):
                state["single_curly"] = max(0, state["single_curly"] - 1)
        elif ch == "«":
            state["guillemet"] += 1
        elif ch == "»":
            state["guillemet"] = max(0, state["guillemet"] - 1)
        elif ch == '"':
            state["double_straight"] = 0 if state["double_straight"] else 1
        elif ch == "'":
            if prev_ch.isalnum() and next_ch.isalnum():
                continue
            if prev_ch.isalnum() and not state["single_straight"]:
                continue
            state["single_straight"] = 0 if state["single_straight"] else 1


def _strip_outer_framing_quotes(lines: list[str]) -> list[str]:
    if len(lines) < 2 or not lines[0] or not lines[-1]:
        return lines
    first_char = lines[0][0]
    closing = _OUTER_QUOTE_PAIRS.get(first_char)
    if closing is None or not lines[-1].endswith(closing):
        return lines
    probe = {
        "double_curly": 0,
        "single_curly": 0,
        "guillemet": 0,
        "double_straight": 0,
        "single_straight": 0,
    }
    all_closers = _right_single_closers_ahead("\n".join(lines))
    _update_quote_state(lines[0], probe, closers_ahead=all_closers[: len(lines[0])])
    if sum(probe.values()) > 0:
        return [lines[0][1:], *lines[1:-1], lines[-1][:-1]]
    return lines


def _chunk_verse_stanza(
    stanza: Sequence[tuple[DocumentBlock, LayoutUnit]],
) -> list[Sequence[tuple[DocumentBlock, LayoutUnit]]]:
    """Split long multi-block verse runs into readable chunks along stanza/punctuation boundaries."""
    n = len(stanza)
    if n <= _VERSE_STANZA_MAX_LINES and _stanza_raw_chars(stanza) <= _VERSE_STANZA_MAX_CHARS:
        return [stanza]

    raw_lines = [block.text[unit.start : unit.end].strip() for block, unit in stanza]
    quote_lines = _strip_outer_framing_quotes(raw_lines)
    quote_state = {
        "double_curly": 0,
        "single_curly": 0,
        "guillemet": 0,
        "double_straight": 0,
        "single_straight": 0,
    }
    all_closers = _right_single_closers_ahead("\n".join(quote_lines))
    balanced_after: list[bool] = []
    offset = 0
    for line in quote_lines:
        line_len = len(line)
        _update_quote_state(
            line,
            quote_state,
            closers_ahead=all_closers[offset : offset + line_len],
        )
        offset += line_len + 1
        balanced_after.append(sum(quote_state.values()) == 0)

    strong_end = [bool(_VERSE_STRONG_END_RE.search(line)) for line in raw_lines]
    medium_end = [bool(_VERSE_MEDIUM_END_RE.search(line)) for line in raw_lines]

    # Symmetric 2-chunk split for 13–16 line riddles (e.g. 8+8 at colon boundary).
    if 12 < n <= 16:
        sym_candidates = [
            cut
            for cut in range(
                max(4, n - _VERSE_STANZA_MAX_LINES),
                min(_VERSE_STANZA_MAX_LINES, n - 4) + 1,
            )
            if balanced_after[cut - 1] and strong_end[cut - 1]
        ]
        if sym_candidates:
            cut = min(
                sym_candidates,
                key=lambda c: (abs(c - n / 2), 0 if c % 4 == 0 else 1, c),
            )
            return [stanza[:cut], stanza[cut:]]

    chunks: list[Sequence[tuple[DocumentBlock, LayoutUnit]]] = []
    pos = 0
    is_quatrain_multiple = n % 4 == 0
    while pos < n:
        rem = stanza[pos:]
        rem_len = n - pos
        if (
            rem_len <= _VERSE_STANZA_MAX_LINES
            and _stanza_raw_chars(rem) <= _VERSE_STANZA_MAX_CHARS
        ):
            chunks.append(rem)
            break
        hi = min(pos + _VERSE_STANZA_MAX_LINES, n - _VERSE_STANZA_MIN_CHUNK_LINES)
        lo = pos + 4
        if lo > hi:
            lo = pos + _VERSE_STANZA_MIN_CHUNK_LINES
        if lo > hi:
            chunks.append(rem)
            break
        candidates = list(range(lo, hi + 1))
        num_chunks = max(2, math.ceil(rem_len / _VERSE_STANZA_MAX_LINES))
        target = rem_len / num_chunks

        def _fit_key(cut: int, *, _pos: int = pos, _target: float = target) -> tuple[int, float, int]:
            chars = _stanza_raw_chars(stanza[_pos:cut])
            return (
                0 if chars <= _VERSE_STANZA_MAX_CHARS else 1,
                abs((cut - _pos) - _target),
                -cut,
            )

        tier1 = [c for c in candidates if balanced_after[c - 1] and strong_end[c - 1]]
        if tier1:
            if is_quatrain_multiple:
                q_tier1 = [c for c in tier1 if c % 4 == 0]
                chosen = min(q_tier1 or tier1, key=_fit_key)
            else:
                chosen = min(tier1, key=_fit_key)
        elif is_quatrain_multiple and (
            tier2 := [
                c
                for c in candidates
                if balanced_after[c - 1] and c % 4 == 0 and medium_end[c - 1]
            ]
        ):
            chosen = min(tier2, key=_fit_key)
        elif (
            tier3 := [c for c in candidates if balanced_after[c - 1] and medium_end[c - 1]]
        ):
            chosen = min(tier3, key=_fit_key)
        elif is_quatrain_multiple and (
            tier4 := [c for c in candidates if balanced_after[c - 1] and c % 4 == 0]
        ):
            chosen = min(tier4, key=_fit_key)
        else:
            balanced_any = [c for c in candidates if balanced_after[c - 1]]
            chosen = min(balanced_any or candidates, key=_fit_key)
        chunks.append(stanza[pos:chosen])
        pos = chosen
    return chunks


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
    show_ipa_variant: bool = True,
    ipa_key_href: str | None = None,
) -> None:
    """Render a contiguous multi-block verse stanza as one or more ``div.lg-unit.lg-poem`` chunks."""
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
            show_ipa_variant=show_ipa_variant,
            ipa_key_href=ipa_key_href,
        )
        return

    chunks = _chunk_verse_stanza(stanza)
    last_chunk_index = len(chunks) - 1
    for chunk_index, chunk in enumerate(chunks):
        classes = ["lg-unit", "lg-poem"]
        if chunk_index > 0:
            classes.append("lg-cont")
        if chunk_index == last_chunk_index:
            classes.append("lg-end")
        if _stanza_visual_volume(chunk) > _LONG_UNIT_CHAR_LIMIT:
            classes.append("lg-unit-long")
        if all(block.attributes.get("align") == "center" for block, _unit in chunk):
            classes.append("center")

        reading = _sub(host, "div", {"class": " ".join(classes)})
        for block, _unit in chunk:
            _place_anchors(reading, block, state)

        # Renumber notes sequentially within each chunk: regular 1..N, standalone IPA a..z.
        line_prepared: list[list[tuple[NumberedNote, tuple[str, ...], str]]] = [
            [] for _ in chunk
        ]
        all_prepared: list[tuple[NumberedNote, tuple[str, ...], str]] = []
        next_regular = 0
        next_ipa = 0
        for line_index, (_block, unit) in enumerate(chunk):
            for numbered in unit.notes:
                body = _visible_body(numbered.note)
                if not (
                    numbered.note.labels
                    or numbered.note.term
                    or numbered.note.ipa
                    or body
                ):
                    continue
                if numbered.number is not None:
                    if numbered.note.is_standalone_ipa:
                        next_ipa += 1
                        renumbered = replace(
                            numbered,
                            number=next_ipa,
                            marker_label=ipa_marker_label(next_ipa),
                        )
                    else:
                        next_regular += 1
                        renumbered = replace(
                            numbered,
                            number=next_regular,
                            marker_label=str(next_regular),
                        )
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

        source = _sub(reading, "p", {"class": "lg-src", **_lang_attrs(source_language)})
        emitted_ref_ids: dict[str, str | None] = {}
        for line_index, (block, unit) in enumerate(chunk):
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
            emitted_ref_ids.update(
                _insert_markers(
                    temp,
                    unit,
                    line_prepared[line_index],
                    is_long=False,
                    state=state,
                )
            )
            if temp.text:
                if len(source):
                    source[-1].tail = (source[-1].tail or "") + temp.text
                else:
                    source.text = (source.text or "") + temp.text
            for child in list(temp):
                source.append(child)

        translated_lines = [
            (block, unit)
            for block, unit in chunk
            if unit.translation and unit.translation.strip()
        ]
        if translated_lines:
            paragraph = _sub(
                reading, "p", {"class": "lg-tr", **_lang_attrs(target_language)}
            )
            for line_index, (block, unit) in enumerate(translated_lines):
                if line_index > 0:
                    _sub(paragraph, "br")
                assert unit.translation is not None
                _append_translation_segments(
                    paragraph, unit.translation, block, state=state
                )

        if all_prepared:
            _append_notes(
                reading,
                all_prepared,
                source_language=source_language,
                target_language=target_language,
                show_ipa_variant=show_ipa_variant,
                emitted_ref_ids=emitted_ref_ids,
                ipa_key_href=ipa_key_href,
            )


def render_unit(
    host: etree._Element,
    block: DocumentBlock,
    unit: LayoutUnit,
    *,
    state: _SectionState,
    source_language: str,
    target_language: str,
    show_ipa_variant: bool = True,
    compact: bool = False,
    ipa_key_href: str | None = None,
) -> None:
    """Append one reading unit to ``host``."""
    classes = ["lg-unit"]
    if unit.continues:
        classes.append("lg-cont")
    if unit.ends_paragraph:
        classes.append("lg-end")
    if compact:
        classes.append("lg-unit-compact")
    if unit.lines:
        classes.append("lg-poem")
    if block.type is BlockType.QUOTE:
        classes.append("lg-quote")
    is_long = _is_long_unit(block, unit)
    if is_long:
        classes.append("lg-unit-long")
    if block.attributes.get("align") == "center":
        classes.append("center")
    reading = _sub(host, "div", {"class": " ".join(classes)})
    heading = block.type is BlockType.HEADING
    if not heading and not unit.continues:
        _place_anchors(reading, block, state)
    source_attributes = _lang_attrs(source_language)
    if not heading:
        source_attributes["class"] = "lg-src"
    source = _sub(reading, _source_tag(block), source_attributes)
    _append_replaced_content(source, block, unit)
    trim_chars = " \t" if unit.lines else " \t\r\n"
    render_start = unit.start
    if unit.continues:
        while render_start < unit.end and block.text[render_start] in trim_chars:
            render_start += 1
    render_end = unit.end
    while render_end > render_start and block.text[render_end - 1] in trim_chars:
        render_end -= 1
    _append_range(
        source,
        block.text,
        _clipped(block.inline_annotations, render_start, render_end),
        start=render_start,
        end=render_end,
        state=state,
    )
    prepared = _prepare_notes(unit, state)
    emitted_ref_ids = _insert_markers(
        source,
        unit,
        prepared,
        render_start=render_start,
        render_end=render_end,
        is_long=is_long,
        state=state,
    )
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
            show_ipa_variant=show_ipa_variant,
            emitted_ref_ids=emitted_ref_ids,
            ipa_key_href=ipa_key_href,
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


def _append_translation_segments(
    host: etree._Element,
    text: str,
    block: DocumentBlock,
    *,
    state: _SectionState,
) -> None:
    """Append translated text with safe inline ``<i>…</i>`` and footnote reference links.

    Validates the whole translation string once before splitting on footnote markers so
    ``[^N]`` inside ``<i>…</i>`` keeps flat valid XHTML (``<i>…</i><a>…</a><i>…</i>``).
    Invalid or foreign HTML fails closed to plain text via ``strip_inline_italics``.
    """
    if validate_inline_italics(text) is not None:
        for segment in translation_segments(text, block):
            if isinstance(segment, str):
                _append_text(host, strip_inline_italics(segment))
                continue
            link = _sub(host, "a", _target_attributes(segment, state))
            link.text = block.text[segment.start : segment.end]
        return

    in_italic = False
    current_italic: etree._Element | None = None
    for segment in translation_segments(text, block):
        if isinstance(segment, str):
            pos = 0
            for match in _ITALIC_TAG_RE.finditer(segment):
                chunk = segment[pos : match.start()]
                if chunk:
                    if in_italic:
                        if current_italic is None:
                            current_italic = _sub(host, "i")
                        _append_text(current_italic, chunk)
                    else:
                        _append_text(host, chunk)
                in_italic = match.group(0) == "<i>"
                current_italic = None
                pos = match.end()
            tail_chunk = segment[pos:]
            if tail_chunk:
                if in_italic:
                    if current_italic is None:
                        current_italic = _sub(host, "i")
                    _append_text(current_italic, tail_chunk)
                else:
                    _append_text(host, tail_chunk)
            continue
        current_italic = None
        link = _sub(host, "a", _target_attributes(segment, state))
        link.text = block.text[segment.start : segment.end]


def _append_translation(
    reading: etree._Element,
    block: DocumentBlock,
    unit: LayoutUnit,
    *,
    state: _SectionState,
    target_language: str,
) -> None:
    """Translation paragraph. The speaker name is not written into it."""
    css_class = "lg-tr lg-heading-tr" if block.type is BlockType.HEADING else "lg-tr"
    paragraph = _sub(reading, "p", {"class": css_class, **_lang_attrs(target_language)})
    assert unit.translation is not None
    _append_translation_segments(paragraph, unit.translation, block, state=state)


def _append_regular_note_item(
    listing: etree._Element,
    numbered: NumberedNote,
    body: tuple[str, ...],
    note_id: str,
    *,
    source_language: str,
    target_language: str,
    show_ipa_variant: bool,
    is_noteref_target: bool = False,
    backref_id: str | None = None,
) -> None:
    marker = numbered.display_marker
    attrs: dict[str, str] = {"id": note_id}
    if marker is None:
        attrs["class"] = "lg-note-plain"
    if is_noteref_target:
        attrs[f"{{{_EPUB_NAMESPACE}}}type"] = "footnote"
    item = _sub(listing, "li", attrs)
    note = numbered.note
    if marker is not None:
        number = _sub(item, "span", {"class": "lg-num"})
        number.text = marker
        number.tail = " "
    for label in note.labels:
        kind = _sub(item, "span", {"class": "lg-kind"})
        kind.text = label
        kind.tail = " "
    variant_suffix = f" ({note.variant.upper()})" if (show_ipa_variant and note.variant) else ""
    has_ipa_form = bool(
        note.term
        and note.ipa
        and note.ipa_form
        and note.ipa_form.strip().casefold() != note.term.strip().casefold()
    )
    if note.term:
        term = _sub(item, "span", {"class": "lg-term", **_lang_attrs(source_language)})
        term.text = note.term
        if has_ipa_form:
            term.tail = " ("
        else:
            term.tail = " " if note.ipa or not body else " — "
        if note.ipa:
            if has_ipa_form:
                ipa_form_el = _sub(
                    item,
                    "span",
                    {"class": "lg-ipa-form", **_lang_attrs(source_language)},
                )
                ipa_form_el.text = note.ipa_form
                ipa_form_el.tail = " "
            pronunciation = _sub(item, "span", {"class": "lg-ipa"})
            pronunciation.text = _slashed(note.ipa)
            if has_ipa_form:
                if body:
                    pronunciation.tail = f"){variant_suffix} — "
                else:
                    pronunciation.tail = f"){variant_suffix}"
            elif body:
                pronunciation.tail = f"{variant_suffix} — "
            else:
                pronunciation.tail = variant_suffix or " "
    elif note.ipa:
        if note.ipa_form and note.ipa_form.strip():
            ipa_form_el = _sub(
                item,
                "span",
                {"class": "lg-ipa-form", **_lang_attrs(source_language)},
            )
            ipa_form_el.text = note.ipa_form.strip()
            ipa_form_el.tail = " "
        pronunciation = _sub(item, "span", {"class": "lg-ipa"})
        pronunciation.text = _slashed(note.ipa)
        if body:
            pronunciation.tail = f"{variant_suffix} — "
        else:
            pronunciation.tail = variant_suffix or None
    body_lang = (
        note.body_language
        if note.body_language and note.body_language != target_language
        else None
    )
    previous: etree._Element | None = None
    if len(body) == 1:
        body_attrs = {"class": "lg-note-body"}
        if body_lang is not None:
            body_attrs.update(_lang_attrs(body_lang))
        span = _sub(item, "span", body_attrs)
        _append_text(span, body[0])
        previous = span
    else:
        for piece in body:
            paragraph = _sub(
                item, "p", _lang_attrs(body_lang) if body_lang is not None else None
            )
            _append_text(paragraph, piece)
            if previous is not None:
                previous.tail = " — "
            previous = paragraph
    if backref_id is not None:
        if previous is not None:
            previous.tail = " "
        elif len(item) > 0:
            last = item[-1]
            if not (last.tail or "").endswith(" "):
                last.tail = (last.tail or "") + " "
        backref = _sub(
            item,
            "a",
            {
                "class": "lg-backref",
                "href": f"#{backref_id}",
                "aria-label": "Вернуться к тексту",
            },
        )
        backref.text = "↩"


def _append_notes(
    reading: etree._Element,
    prepared: Sequence[tuple[NumberedNote, tuple[str, ...], str]],
    *,
    source_language: str,
    target_language: str,
    show_ipa_variant: bool = True,
    emitted_ref_ids: Mapping[str, str | None] | None = None,
    ipa_key_href: str | None = None,
) -> None:
    """One list: regular notes, grouped standalone IPA, then speaker notes."""
    listing = _sub(
        reading, "ol", {"class": "lg-notes", **_lang_attrs(target_language)}
    )
    regular = [
        entry
        for entry in prepared
        if not entry[0].note.is_standalone_ipa and entry[0].note.origin != "speaker"
    ]
    standalone_ipa = [
        entry for entry in prepared if entry[0].note.is_standalone_ipa
    ]
    speakers = [
        entry
        for entry in prepared
        if not entry[0].note.is_standalone_ipa and entry[0].note.origin == "speaker"
    ]

    emitted = emitted_ref_ids or {}
    for numbered, body, note_id in regular:
        _append_regular_note_item(
            listing,
            numbered,
            body,
            note_id,
            source_language=source_language,
            target_language=target_language,
            show_ipa_variant=show_ipa_variant,
            is_noteref_target=note_id in emitted,
            backref_id=emitted.get(note_id),
        )

    if standalone_ipa:
        group_item = _sub(listing, "li", {"class": "lg-note-plain lg-ipa-group"})
        kind = _sub(group_item, "span", {"class": "lg-kind"})
        kind.text = "Произношение:"
        kind.tail = " "
        last_idx = len(standalone_ipa) - 1
        last_entry_el: etree._Element | None = None
        for index, (numbered, _body, note_id) in enumerate(standalone_ipa):
            note = numbered.note
            entry_el = _sub(
                group_item, "span", {"class": "lg-ipa-item", "id": note_id}
            )
            marker = numbered.display_marker
            if marker is not None:
                number = _sub(entry_el, "span", {"class": "lg-num"})
                number.text = marker
                number.tail = " "
            if note.term:
                term = _sub(
                    entry_el,
                    "span",
                    {"class": "lg-term", **_lang_attrs(source_language)},
                )
                term.text = note.term
                if note.ipa:
                    term.tail = " "
            if note.ipa:
                pronunciation = _sub(entry_el, "span", {"class": "lg-ipa"})
                pronunciation.text = _slashed(note.ipa)
                if show_ipa_variant and note.variant:
                    pronunciation.tail = f" ({note.variant.upper()})"
            if index < last_idx:
                entry_el.tail = "; "
            last_entry_el = entry_el
        if ipa_key_href is not None:
            if last_entry_el is not None:
                last_entry_el.tail = " "
            key_link = _sub(
                group_item,
                "a",
                {
                    "class": "lg-ipa-key-link",
                    "href": ipa_key_href,
                    "title": "Ключ к знакам транскрипции",
                },
            )
            key_link.text = "(ключ)"

    for numbered, body, note_id in speakers:
        _append_regular_note_item(
            listing,
            numbered,
            body,
            note_id,
            source_language=source_language,
            target_language=target_language,
            show_ipa_variant=show_ipa_variant,
        )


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
    *,
    render_start: int | None = None,
    render_end: int | None = None,
    is_long: bool = False,
    state: _SectionState | None = None,
) -> dict[str, str | None]:
    """Marker links after each numbered marker that falls inside this slice.

    Returns ``{note_id: ref_id | None}`` strictly for regular notes whose
    ``noteref`` link was actually emitted into ``source``. ``ref_id`` is set
    only when ``is_long=True``.
    """
    r_start = unit.start if render_start is None else render_start
    r_end = unit.end if render_end is None else render_end
    grouped: dict[int, list[tuple[int, str, str, bool, bool]]] = {}
    for index, (numbered, _, note_id) in enumerate(prepared):
        label = numbered.display_marker
        if label is None or numbered.note.marker_end is None:
            continue
        raw_offset = numbered.note.marker_end
        if unit.start < raw_offset <= unit.end:
            offset = min(max(raw_offset, r_start), r_end)
            is_noteref = (
                not numbered.note.is_standalone_ipa and numbered.note.origin != "speaker"
            )
            grouped.setdefault(offset, []).append(
                (index, label, note_id, numbered.note.is_standalone_ipa, is_noteref)
            )
    emitted_ref_ids: dict[str, str | None] = {}
    for offset in sorted(grouped, reverse=True):
        group: list[tuple[str, str, bool, bool, str | None]] = []
        for _, label, note_id, is_standalone_ipa, is_noteref in sorted(
            grouped[offset], key=lambda item: item[0]
        ):
            ref_id: str | None = None
            if is_noteref:
                if is_long:
                    ref_id = (
                        _unique_id(f"ref-{note_id}", state.used_ids)
                        if state is not None
                        else f"ref-{note_id}"
                    )
                emitted_ref_ids[note_id] = ref_id
            group.append((label, note_id, is_standalone_ipa, is_noteref, ref_id))
        _insert_marker_group(source, offset - r_start, group)
    _separate_adjacent_markers(source)
    return emitted_ref_ids


def _marker_link(
    label: str,
    note_id: str,
    *,
    is_standalone_ipa: bool = False,
    is_noteref: bool = False,
    ref_id: str | None = None,
) -> etree._Element:
    """Build one footnote reference link ``<a class="lg-ref[ lg-ref-ipa]"><sup>N</sup></a>``."""
    css_class = "lg-ref lg-ref-ipa" if is_standalone_ipa else "lg-ref"
    attrs: dict[str, str] = {"class": css_class, "href": f"#{note_id}"}
    if is_noteref:
        attrs[f"{{{_EPUB_NAMESPACE}}}type"] = "noteref"
        if ref_id is not None:
            attrs["id"] = ref_id
    link = _element("a", attrs)
    _sub(link, "sup").text = str(label)
    return link


def _marker_separator() -> etree._Element:
    """Build separator ``<sup class="lg-ref-sep">,</sup>`` between adjacent markers."""
    sep = _element("sup", {"class": "lg-ref-sep"})
    sep.text = ","
    return sep


def _insert_marker_group(
    source: etree._Element,
    position: int,
    group: Sequence[tuple[str, str, bool, bool, str | None]],
) -> None:
    """Place a group of ``a.lg-ref`` links at ``position`` without nesting inside a link."""
    if not group:
        return
    links = [
        _marker_link(
            label,
            note_id,
            is_standalone_ipa=is_standalone_ipa,
            is_noteref=is_noteref,
            ref_id=ref_id,
        )
        for label, note_id, is_standalone_ipa, is_noteref, ref_id in group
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
