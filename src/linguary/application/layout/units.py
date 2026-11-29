"""Reading units projected from display parts of one block.

A unit is one part plus the translation of its translated segments, the
speaker of a dialogue line that starts inside it, and the notes that belong
to that part. Nothing is persisted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.parts import LayoutPart, compose_parts
from linguary.domain import BlockProcessingResult, BlockTreatment, BlockType, DocumentBlock

_SOFT_HYPHEN = re.compile("\u00ad")
_COMBINING_ACUTE = re.compile("\u0301")
_INLINE_EN_DASH = re.compile(" – ")
_GERMAN_QUOTES = re.compile(r"„([^„“”]+)[“”]")
_ASCII_ELLIPSIS = re.compile(r"(?<![.?!])\.{3}(?!\.)")
_INTERRUPTED_DASH = re.compile(
    r"(?<=[А-Яа-яЁёA-Za-z])[–—](?=[ \t\u00a0]*(?:$|\n|[»”\"“])|,|[ \t\u00a0]+—)"
)
_TRAILING_DANGLING_DASH = re.compile(
    r"(?<=[А-Яа-яЁёA-Za-z0-9])[ \t\u00a0]+[–—][ \t\u00a0]*(?=$|\n)"
)
_SPACE_BEFORE_ELLIPSIS = re.compile(r"(?<=[\w«(\[])[ \t\u00a0]+…")
_MULTI_SPACE_AFTER_DASH_ELLIPSIS = re.compile(r"(?<=—)[ \t\u00a0]{2,}(?=…)")
_SPACE_AFTER_ELLIPSIS_CLOSING = re.compile(r"…[ \t\u00a0]+(?=[»)\],;:?!])")
_SPACE_AFTER_LEADING_ELLIPSIS = re.compile(
    r"((?:^|\n|—[ \t\u00a0]|[«(\[]|[.!?][ \t\u00a0])…)[ \t\u00a0]+(?=\w)"
)
_MULTI_SPACE_AFTER_ELLIPSIS = re.compile(r"…[ \t\u00a0]{2,}")
_TRAILING_SPACE_AFTER_ELLIPSIS = re.compile(r"…[ \t\u00a0]+(?=$|\n)")


@dataclass(frozen=True, slots=True)
class NumberedNote:
    """One note and its number inside its layout unit.

    `number` is none when the note has no marker. A speaker line shown because
    the unit has no translation is also unnumbered.
    """

    number: int | None
    note: LayoutNote


@dataclass(frozen=True, slots=True)
class LayoutUnit:
    """One display part of a block and the reading layers under it."""

    block_id: str
    start: int
    end: int
    translation: str | None
    speaker: str | None
    notes: tuple[NumberedNote, ...]
    continues: bool
    ends_paragraph: bool
    lines: bool


def block_units(
    block: DocumentBlock,
    result: BlockProcessingResult | None,
    treatments: Sequence[BlockTreatment | None],
    notes: Sequence[LayoutNote],
    speakers: Mapping[tuple[int, int], str | tuple[str, ...]],
    *,
    target_language: str | None = None,
    is_poem: bool = False,
) -> tuple[LayoutUnit, ...]:
    """Project `block` into reading units.

    `treatments` has one entry per `block.segment_spans`; a different length
    raises `ValueError`. Parts come from `compose_parts`. The only unit does
    not continue and ends the paragraph. Each later unit continues, and only
    the last of them ends the paragraph.

    A note with `marker_end` is placed on the part where
    `start < marker_end <= end` and numbered from 1 in increasing marker order
    independently inside each part. A note without a marker stays on the last
    part and is not numbered. A marker that sits on no part stays on the last
    part and is numbered with that part.

    A part translation joins the non-empty translations of that part's
    `TRANSLATE` segments, the same way `rebuild_translation` joins them. No
    such text, including when `result` is none, leaves the translation empty.
    A one-span `TRANSLATE` block is the exception: an empty slot join uses
    `translated_text` when that string is non-empty. Several spans with no
    segment translations do the same once, on one unit that covers the block.
    A result that carries segment translations still joins only those slots.

    `speakers` maps a dialogue line `(line_start, line_end)` to a name. The
    unit containing `line_start` (`start <= line_start < end`) records the
    earliest such name and does not write it into the translation. When that
    unit has no translation, an unnumbered note `Говорит {name}` with origin
    `speaker` is appended. `lines` is true for `BlockType.POEM` or when
    `is_poem` is true, on every unit of that block.
    """
    chosen = tuple(treatments)
    spans = block.segment_spans
    if len(chosen) != len(spans):
        raise ValueError(
            f"число режимов {len(chosen)} не совпадает с числом сегментов {len(spans)}"
        )
    parts = compose_parts(block, chosen)
    whole = _whole_block_translation(result, chosen)
    if whole is not None:
        spans = block.segment_spans
        parts = (
            LayoutPart(
                start=spans[0].start,
                end=spans[-1].end,
                treatment=BlockTreatment.TRANSLATE,
                segments=tuple(range(len(spans))),
            ),
        )
    normalized_notes = tuple(
        _normalize_display_note(note, target_language) for note in notes
    )
    note_buckets = _notes_by_part(parts, normalized_notes)
    speaker_names = _speakers_by_part(parts, speakers)
    poem = block.type is BlockType.POEM or is_poem
    last = len(parts) - 1
    units: list[LayoutUnit] = []
    for index, part in enumerate(parts):
        translation = whole if whole is not None else _part_translation(part, result, chosen)
        if translation is not None:
            translation = _normalize_display_translation(translation, target_language)
        speaker_entry = speaker_names[index]
        speaker = None if speaker_entry is None else _format_speaker_names(speaker_entry)
        part_notes = list(note_buckets[index])
        if speaker_entry is not None and translation is None:
            part_notes.append(_speaker_note(speaker_entry))
        units.append(
            LayoutUnit(
                block_id=block.id,
                start=part.start,
                end=part.end,
                translation=translation,
                speaker=speaker,
                notes=tuple(part_notes),
                continues=index > 0,
                ends_paragraph=index == last,
                lines=poem,
            )
        )
    return tuple(units)


def _whole_block_translation(
    result: BlockProcessingResult | None,
    treatments: tuple[BlockTreatment | None, ...],
) -> str | None:
    """Block translation shown once when no segment slot has text.

    One span stays on the fallback in `_part_translation`. Slots still win.
    """
    if result is None or len(treatments) < 2:
        return None
    if any(text and text.strip() for text in result.segment_translations):
        return None
    if any(mode is not BlockTreatment.TRANSLATE for mode in treatments):
        return None
    stored = result.translated_text
    if not stored or not stored.strip():
        return None
    return stored


def _part_translation(
    part: LayoutPart,
    result: BlockProcessingResult | None,
    treatments: tuple[BlockTreatment | None, ...],
) -> str | None:
    """Join translations of this part's `TRANSLATE` segments.

    An empty join on a one-span `TRANSLATE` block uses `translated_text`.
    """
    if result is None:
        return None
    texts = result.segment_translations
    pieces: list[str] = []
    for index in part.segments:
        if treatments[index] != BlockTreatment.TRANSLATE:
            continue
        if index >= len(texts):
            continue
        text = texts[index]
        if text and text.strip():
            pieces.append(text)
    if pieces:
        return " ".join(pieces)
    stored = result.translated_text
    if (
        len(treatments) == 1
        and treatments[0] is BlockTreatment.TRANSLATE
        and part.segments == (0,)
        and stored
        and stored.strip()
    ):
        return stored
    return None


def _notes_by_part(
    parts: Sequence[LayoutPart],
    notes: Sequence[LayoutNote],
) -> list[list[NumberedNote]]:
    """Bucket notes by owning part and number marked notes from 1 in each part."""
    raw_buckets: list[list[LayoutNote]] = [[] for _ in parts]
    if not parts:
        return []
    for note in notes:
        raw_buckets[_part_index(parts, note.marker_end)].append(note)
    buckets: list[list[NumberedNote]] = []
    for bucket in raw_buckets:
        numbered = list(_numbered(bucket))
        numbered.sort(key=_note_order)
        buckets.append(numbered)
    return buckets


def _numbered(notes: Sequence[LayoutNote]) -> tuple[NumberedNote, ...]:
    """Assign 1..n by increasing marker. Notes without a marker stay unnumbered."""
    marked = sorted(
        (index for index, note in enumerate(notes) if note.marker_end is not None),
        key=lambda index: (notes[index].marker_end, index),
    )
    numbers = {index: number for number, index in enumerate(marked, start=1)}
    return tuple(NumberedNote(numbers.get(index), note) for index, note in enumerate(notes))


def _part_index(parts: Sequence[LayoutPart], marker_end: int | None) -> int:
    """Part that ends at `marker_end`. No marker, or no match, is the last part."""
    if marker_end is None:
        return len(parts) - 1
    for index, part in enumerate(parts):
        if part.start < marker_end <= part.end:
            return index
    return len(parts) - 1


def _note_order(item: NumberedNote) -> tuple[bool, int]:
    """Marked notes by offset, then unmarked notes. Equal keys keep source order."""
    marker = item.note.marker_end
    if marker is None:
        return (True, 0)
    return (False, marker)


def _speakers_by_part(
    parts: Sequence[LayoutPart],
    speakers: Mapping[tuple[int, int], str | tuple[str, ...]],
) -> list[str | tuple[str, ...] | None]:
    """Name (or joint names tuple) of the earliest line that starts inside each part.

    `line_end` does not choose the part. It only orders two lines that start
    at the same offset. A later line in the same part does not replace it.
    """
    chosen: list[str | tuple[str, ...] | None] = [None] * len(parts)
    ranked = sorted(speakers.items(), key=lambda item: (item[0][0], item[0][1]))
    for (line_start, _line_end), name in ranked:
        for index, part in enumerate(parts):
            if part.start <= line_start < part.end:
                if chosen[index] is None:
                    chosen[index] = name
                break
    return chosen


def _format_speaker_names(entry: str | tuple[str, ...]) -> str:
    """Format a single speaker or joint speaker tuple into a display string."""
    if isinstance(entry, str):
        return entry
    if not entry:
        return ""
    if len(entry) == 1:
        return entry[0]
    if len(entry) == 2:
        return f"{entry[0]} и {entry[1]}"
    return f"{', '.join(entry[:-1])} и {entry[-1]}"


def _is_russian(target_language: str | None) -> bool:
    return (target_language or "").strip().lower() == "ru"


def _normalize_display_note(note: LayoutNote, target_language: str | None) -> LayoutNote:
    """Normalize Russian display typography in `note.body`, leaving `term` and `ipa` intact."""
    if not _is_russian(target_language) or not note.body:
        return note
    normalized_body = tuple(
        _normalize_outer_note_quotes(_normalize_display_translation(paragraph, target_language))
        for paragraph in note.body
    )
    if normalized_body == note.body:
        return note
    return replace(note, body=normalized_body)


def _normalize_outer_note_quotes(text: str) -> str:
    """Replace outer paired `“...”` and `"..."` with `«...»` in Russian notes in O(N) time.

    Quotes inside existing `«…»`, straight `"` immediately after a digit (e.g. `6"`),
    empty, multiline, guillemet-containing, or unpaired quotes stay untouched.
    """
    if '"' not in text and "“" not in text:
        return text
    chars = list(text)
    depth = 0
    curly_depth = 0
    curly_open = -1
    curly_valid = False
    straight_open = -1
    straight_valid = False
    straight_pairs: list[tuple[int, int]] = []
    for index, char in enumerate(text):
        if char == "«":
            depth += 1
            if curly_depth > 0:
                curly_valid = False
            if straight_open >= 0:
                straight_valid = False
        elif char == "»":
            depth = max(0, depth - 1)
            if curly_depth > 0:
                curly_valid = False
            if straight_open >= 0:
                straight_valid = False
        elif char in ("\n", "\r"):
            if curly_depth > 0:
                curly_valid = False
            if straight_open >= 0:
                straight_valid = False
        elif char == "“":
            if depth == 0 and straight_open < 0:
                if curly_depth == 0:
                    curly_open = index
                    curly_valid = True
                curly_depth += 1
        elif char == "”":
            if curly_depth > 0:
                curly_depth -= 1
                if curly_depth == 0:
                    if (
                        curly_valid
                        and depth == 0
                        and curly_open >= 0
                        and index > curly_open + 1
                        and text[curly_open + 1 : index].strip()
                    ):
                        chars[curly_open] = "«"
                        chars[index] = "»"
                    curly_open = -1
                    curly_valid = False
        elif char == '"':
            if depth != 0 or curly_depth > 0:
                continue
            if straight_open < 0:
                if index > 0 and text[index - 1].isdigit():
                    continue
                straight_open = index
                straight_valid = True
            else:
                if (
                    straight_valid
                    and index > straight_open + 1
                    and text[straight_open + 1 : index].strip()
                ):
                    straight_pairs.append((straight_open, index))
                straight_open = -1
                straight_valid = False
    if straight_open < 0:
        for open_idx, close_idx in straight_pairs:
            chars[open_idx] = "«"
            chars[close_idx] = "»"
    return "".join(chars)


def _normalize_display_translation(text: str, target_language: str | None) -> str:
    """Clean invisible soft hyphens and Russian display typography at display projection."""
    cleaned = _SOFT_HYPHEN.sub("", text)
    if _is_russian(target_language):
        cleaned = _COMBINING_ACUTE.sub("", cleaned)
        cleaned = _INLINE_EN_DASH.sub(" — ", cleaned)
        cleaned = _normalize_outer_german_quotes(cleaned)
        cleaned = _ASCII_ELLIPSIS.sub("…", cleaned)
        cleaned = _INTERRUPTED_DASH.sub("…", cleaned)
        cleaned = _TRAILING_DANGLING_DASH.sub("…", cleaned)
        cleaned = _normalize_ellipsis_spacing(cleaned)
    return cleaned


def _normalize_ellipsis_spacing(text: str) -> str:
    """Clean stray spaces around `…` while preserving `— …` and normal post-ellipsis spacing."""
    if "…" not in text:
        return text
    cleaned = _SPACE_BEFORE_ELLIPSIS.sub("…", text)
    cleaned = _MULTI_SPACE_AFTER_DASH_ELLIPSIS.sub(" ", cleaned)
    cleaned = _SPACE_AFTER_ELLIPSIS_CLOSING.sub("…", cleaned)
    cleaned = _SPACE_AFTER_LEADING_ELLIPSIS.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_AFTER_ELLIPSIS.sub("… ", cleaned)
    cleaned = _TRAILING_SPACE_AFTER_ELLIPSIS.sub("…", cleaned)
    return cleaned


def _normalize_outer_german_quotes(text: str) -> str:
    """Replace `„…“` / `„…”` with `«…»` only outside open Russian guillemets `«…»`.

    Nested `«… „…“ …»` is standard Russian typography and stays intact.
    """
    if "„" not in text:
        return text
    out: list[str] = []
    depth = 0
    cursor = 0
    length = len(text)
    while cursor < length:
        char = text[cursor]
        if char == "«":
            depth += 1
            out.append(char)
            cursor += 1
        elif char == "»":
            depth = max(0, depth - 1)
            out.append(char)
            cursor += 1
        elif char == "„" and depth == 0:
            match = _GERMAN_QUOTES.match(text, cursor)
            if match is not None and "«" not in match.group(1) and "»" not in match.group(1):
                out.append(f"«{match.group(1)}»")
                cursor = match.end()
            else:
                out.append(char)
                cursor += 1
        else:
            out.append(char)
            cursor += 1
    return "".join(out)


def _speaker_note(entry: str | tuple[str, ...]) -> NumberedNote:
    """Unnumbered note used when a speaker's unit has no translation."""
    if isinstance(entry, str):
        label = f"Говорит {entry}"
    elif len(entry) == 1:
        label = f"Говорит {entry[0]}"
    else:
        label = f"Говорят {_format_speaker_names(entry)}"
    return NumberedNote(
        None,
        LayoutNote(
            labels=(),
            term=None,
            ipa=None,
            variant=None,
            body=(label,),
            marker_end=None,
            origin="speaker",
            difficulty_kinds=(),
        ),
    )
