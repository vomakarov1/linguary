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
from linguary.application.layout.sentences import (
    has_balanced_guillemets,
    has_balanced_italics,
    split_aligned_sentence_spans,
)
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    InlineAnnotationType,
)
from linguary.domain.inline_markup import strip_inline_italics

_LAYOUT_SPLIT_MIN_SRC_CHARS = 400
_LAYOUT_SPLIT_MIN_TOTAL_CHARS = 900
_LAYOUT_SPLIT_MIN_SRC_FLOOR = 340
_LAYOUT_SPLIT_TARGET_CHARS = 280
_LAYOUT_SPLIT_MIN_PART_CHARS = 120
_LAYOUT_SPLIT_MAX_PART_CHARS = 360
_LAYOUT_SPLIT_MAX_SHARE_DRIFT = 0.15
_LAYOUT_SPLIT_MIN_RATIO_FACTOR = 0.45
_LAYOUT_SPLIT_MAX_RATIO_FACTOR = 2.2
_UNSPLITTABLE_ANNOTATION_TYPES = frozenset(
    {InlineAnnotationType.LINK, InlineAnnotationType.FOOTNOTE_REFERENCE}
)
_INNER_ENGLISH_APOSTROPHE_RE = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z])")
_STRAIGHT_SINGLE_QUOTED_PHRASE_RE = re.compile(
    r"(?<![A-Za-z0-9])'([^\s'\n][^'\n]*\s[^'\n]*[^\s'\n])'(?![A-Za-z0-9])"
)
_REMAINING_ENGLISH_APOSTROPHE_RE = re.compile(
    r"(?P<quoted>(?<![A-Za-z0-9])'[A-Za-z’]+(?:-[A-Za-z’]+)*[.,!?;:…]*'(?![A-Za-z0-9]))"
    r"|(?P<apos>(?<=[A-Za-z]s)'(?!\w)|(?<=[A-Za-z]in)'(?!\w)|(?<![A-Za-z0-9])'(?=[A-Za-z]))",
    re.IGNORECASE,
)
_LEADING_CONTRACTION_STEMS = frozenset(
    {
        "s",
        "d",
        "ll",
        "ve",
        "re",
        "m",
        "t",
        "scuse",
        "em",
        "im",
        "er",
        "ere",
        "ave",
        "ad",
        "ome",
        "cause",
        "bout",
        "round",
        "cept",
        "nough",
        "undred",
        "undreds",
        "cos",
        "coz",
        "til",
        "till",
        "tis",
        "twas",
        "twere",
        "twill",
        "twould",
        "taint",
        "fraid",
        "neath",
        "gainst",
        "spect",
        "allo",
        "ello",
        "appen",
        "appened",
        "ouse",
        "orse",
        "eart",
        "ead",
        "alf",
        "urry",
        "ungry",
        "eard",
        "eavy",
    }
)
_AMBIGUOUS_LEADING_CONTRACTION_STEMS = frozenset({"is", "old", "at", "as"})
_CLOSING_POSSESSIVE_OR_ING_RE = re.compile(r"(?:[A-Za-z]s|[A-Za-z]in)$", re.IGNORECASE)
_FOLLOWING_WORD_RE = re.compile(r"\s+([A-Za-z]+)")
_NON_POSSESSIVE_FOLLOWERS = frozenset(
    {
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "of",
        "from",
        "said",
        "asked",
        "replied",
    }
)
_LEADING_WORD_RE = re.compile(r"[A-Za-z]+")
_GLOSS_ABBREV_END_RE = re.compile(
    r"(?:^|\s)(?:др|см|ср|г|в|руб|тыс|млн)\.$",
    re.IGNORECASE,
)

_SOFT_HYPHEN = re.compile("\u00ad")
_COMBINING_ACUTE = re.compile("\u0301")
_INLINE_EN_DASH = re.compile(" – ")
_GERMAN_QUOTES = re.compile(r"„([^„“”]+)[“”]")
_ASCII_ELLIPSIS = re.compile(r"(?<![.?!])\.{3}(?!\.)")
_INTERRUPTED_DASH = re.compile(
    r"(?<=[А-Яа-яЁёA-Za-z])[–—](?=(?:[ \t\u00a0]*</i>)?[ \t\u00a0]*(?:$|\n|[»”\"“])|(?:</i>)?(?:,|[ \t\u00a0]+—))"
)
_TRAILING_DANGLING_DASH = re.compile(
    r"(?<=[А-Яа-яЁёA-Za-z0-9])[ \t\u00a0]+[–—][ \t\u00a0]*(?=(?:</i>)?[ \t\u00a0]*(?:$|\n))"
)
_SPACE_BEFORE_ELLIPSIS = re.compile(r"(?<=[\w«(\[])[ \t\u00a0]+…")
_MULTI_SPACE_AFTER_DASH_ELLIPSIS = re.compile(r"(?<=—)[ \t\u00a0]{2,}(?=…)")
_SPACE_AFTER_ELLIPSIS_CLOSING = re.compile(r"…[ \t\u00a0]+(?=[»)\],;:?!])")
_SPACE_AFTER_LEADING_ELLIPSIS = re.compile(
    r"((?:^|\n|—[ \t\u00a0]|[«(\[]|[.!?][ \t\u00a0])…)[ \t\u00a0]+(?=\w)"
)
_MULTI_SPACE_AFTER_ELLIPSIS = re.compile(r"…[ \t\u00a0]{2,}")
_TRAILING_SPACE_AFTER_ELLIPSIS = re.compile(
    r"…[ \t\u00a0]+(?=(?:</i>)?[ \t\u00a0]*(?:$|\n))"
)


@dataclass(frozen=True, slots=True)
class NumberedNote:
    """One note and its number inside its layout unit.

    `number` is none when the note has no inline marker (including standalone
    IPA notes and speaker lines shown because the unit has no translation).
    `marker_label` overrides the rendered inline marker when set; when omitted,
    `display_marker` falls back to `str(number)`.
    """

    number: int | None
    note: LayoutNote
    marker_label: str | None = None

    @property
    def display_marker(self) -> str | None:
        """Display label for this note's inline marker (`1, 2, ...`)."""
        if self.marker_label is not None:
            return self.marker_label
        return None if self.number is None else str(self.number)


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
    source_language: str | None = None,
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
    part_pairs: list[tuple[LayoutPart, str | None]] = []
    for part in parts:
        translation = whole if whole is not None else _part_translation(part, result, chosen)
        if translation is not None:
            translation = _normalize_display_translation(translation, target_language)
        part_pairs.append((part, translation))
    poem = block.type is BlockType.POEM or is_poem
    if len(part_pairs) == 1:
        part_pairs = _split_long_translated_part(
            block,
            part_pairs[0][0],
            part_pairs[0][1],
            normalized_notes,
            source_language=source_language,
            target_language=target_language,
            is_poem=poem,
        )
    elif len(part_pairs) > 1:
        part_pairs = _merge_unbalanced_quote_parts(part_pairs)
    effective_parts = tuple(part for part, _ in part_pairs)
    note_buckets = _notes_by_part(effective_parts, normalized_notes, block.text)
    speaker_names = _speakers_by_part(effective_parts, speakers)
    last = len(part_pairs) - 1
    units: list[LayoutUnit] = []
    for index, (part, translation) in enumerate(part_pairs):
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


def _split_long_translated_part(
    block: DocumentBlock,
    part: LayoutPart,
    translation: str | None,
    notes: Sequence[LayoutNote],
    *,
    source_language: str | None,
    target_language: str | None,
    is_poem: bool,
) -> list[tuple[LayoutPart, str | None]]:
    """Split a long monolithic translated paragraph into balanced sentence-aligned subparts."""
    if (
        block.type not in {BlockType.PARAGRAPH, BlockType.QUOTE}
        or is_poem
        or translation is None
        or not translation.strip()
    ):
        return [(part, translation)]
    src_slice = block.text[part.start : part.end]
    src_len = len(src_slice)
    plain_tr_len = len(strip_inline_italics(translation))
    notes_chars = sum(
        len(note.term or "")
        + len(note.ipa or "")
        + sum(len(label) for label in note.labels)
        + sum(len(piece) for piece in note.body)
        for note in notes
    )
    total_chars = src_len + plain_tr_len + notes_chars
    if not (
        src_len >= _LAYOUT_SPLIT_MIN_SRC_CHARS
        or (
            src_len >= _LAYOUT_SPLIT_MIN_SRC_FLOOR
            and total_chars >= _LAYOUT_SPLIT_MIN_TOTAL_CHARS
        )
    ):
        return [(part, translation)]
    en_spans = split_aligned_sentence_spans(src_slice, language=source_language or "en")
    ru_spans = split_aligned_sentence_spans(translation, language=target_language or "ru")
    n = len(en_spans)
    if n != len(ru_spans) or n < 2:
        return [(part, translation)]
    unsplittable = tuple(
        ann
        for ann in block.inline_annotations
        if ann.type in _UNSPLITTABLE_ANNOTATION_TYPES
    )
    total_en = max(1, src_len)
    total_ru = max(1, plain_tr_len)
    total_ratio = plain_tr_len / total_en

    ru_cum_plain = [0] * (n + 1)
    for idx, (r_start, r_end) in enumerate(ru_spans):
        ru_cum_plain[idx + 1] = ru_cum_plain[idx] + len(
            strip_inline_italics(translation[r_start:r_end])
        )

    valid_cut = [False] * (n + 1)
    valid_cut[0] = True
    valid_cut[n] = True
    for cut in range(1, n):
        abs_cut = part.start + en_spans[cut][0]
        if any(ann.start < abs_cut < ann.end for ann in unsplittable):
            continue
        en_cum_share = en_spans[cut][0] / total_en
        ru_cum_share = ru_cum_plain[cut] / total_ru
        if abs(en_cum_share - ru_cum_share) > _LAYOUT_SPLIT_MAX_SHARE_DRIFT:
            continue
        valid_cut[cut] = True

    min_ratio = _LAYOUT_SPLIT_MIN_RATIO_FACTOR * total_ratio
    max_ratio = _LAYOUT_SPLIT_MAX_RATIO_FACTOR * total_ratio
    best_cost: list[float | None] = [None] * (n + 1)
    prev_cut: list[int] = [-1] * (n + 1)
    best_cost[0] = 0.0
    for end_idx in range(1, n + 1):
        if not valid_cut[end_idx]:
            continue
        for start_idx in range(end_idx):
            start_cost = best_cost[start_idx]
            if start_cost is None:
                continue
            if start_idx == 0 and end_idx == n:
                continue
            en_chunk = src_slice[en_spans[start_idx][0] : en_spans[end_idx - 1][1]].strip()
            en_len = len(en_chunk)
            if en_len < _LAYOUT_SPLIT_MIN_PART_CHARS:
                continue
            if end_idx - start_idx > 1 and en_len > _LAYOUT_SPLIT_MAX_PART_CHARS:
                continue
            ru_chunk = translation[ru_spans[start_idx][0] : ru_spans[end_idx - 1][1]].strip()
            plain_ru_chunk = strip_inline_italics(ru_chunk).strip()
            if not plain_ru_chunk:
                continue
            if not (has_balanced_guillemets(ru_chunk) and has_balanced_italics(ru_chunk)):
                continue
            ratio_chunk = len(plain_ru_chunk) / max(1, en_len)
            if not (min_ratio <= ratio_chunk <= max_ratio):
                continue
            cost = start_cost + float((en_len - _LAYOUT_SPLIT_TARGET_CHARS) ** 2)
            current_best = best_cost[end_idx]
            if current_best is None or cost < current_best:
                best_cost[end_idx] = cost
                prev_cut[end_idx] = start_idx

    if best_cost[n] is None:
        return [(part, translation)]

    groups: list[tuple[int, int]] = []
    cursor = n
    while cursor > 0:
        prev = prev_cut[cursor]
        if prev < 0:
            return [(part, translation)]
        groups.append((prev, cursor))
        cursor = prev
    groups.reverse()
    if len(groups) < 2:
        return [(part, translation)]

    subparts: list[tuple[LayoutPart, str | None]] = []
    for start_idx, end_idx in groups:
        sub_start = part.start + en_spans[start_idx][0]
        sub_end = part.start + en_spans[end_idx - 1][1]
        sub_tr = translation[ru_spans[start_idx][0] : ru_spans[end_idx - 1][1]].strip()
        subparts.append(
            (
                LayoutPart(
                    start=sub_start,
                    end=sub_end,
                    treatment=part.treatment,
                    segments=part.segments,
                ),
                sub_tr,
            )
        )
    return subparts


def _unclosed_guillemet_depth(text: str) -> int:
    """Count unclosed `«` depth at the end of `text`."""
    depth = 0
    for ch in text:
        if ch == "«":
            depth += 1
        elif ch == "»":
            depth = max(0, depth - 1)
    return depth


def _merge_unbalanced_quote_parts(
    part_pairs: Sequence[tuple[LayoutPart, str | None]],
) -> list[tuple[LayoutPart, str | None]]:
    """Merge adjacent translated parts when an opening `«` is closed in a following translated part."""
    merged: list[tuple[LayoutPart, str | None]] = []
    n = len(part_pairs)
    index = 0
    while index < n:
        part, tr = part_pairs[index]
        if tr is None:
            merged.append((part, tr))
            index += 1
            continue
        depth = _unclosed_guillemet_depth(tr)
        if depth <= 0:
            merged.append((part, tr))
            index += 1
            continue
        end_index = index
        cur_depth = depth
        while end_index + 1 < n and cur_depth > 0:
            _next_part, next_tr = part_pairs[end_index + 1]
            if next_tr is None:
                break
            end_index += 1
            for ch in next_tr:
                if ch == "«":
                    cur_depth += 1
                elif ch == "»":
                    cur_depth = max(0, cur_depth - 1)
        if cur_depth == 0 and end_index > index:
            chain = part_pairs[index : end_index + 1]
            combined_part = LayoutPart(
                start=chain[0][0].start,
                end=chain[-1][0].end,
                treatment=chain[0][0].treatment,
                segments=tuple(seg for p, _ in chain for seg in p.segments),
            )
            combined_tr = " ".join(piece for _, piece in chain if piece is not None)
            merged.append((combined_part, combined_tr))
            index = end_index + 1
        else:
            merged.append((part, tr))
            index += 1
    return merged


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


_REJECTED_GLOSS = (
    r"(?:,\s*(?:а\s+)?не\b|[,;]?\s*(?:теряя\s+значение|не\s+(?:в\s+значении|означает)))"
    r"\s*(?:[«\"“„'](?P<quoted>[^»\"”’']+)[»\"”’']|(?P<plain>[^.!?;,:]+))"
    r"(?=\s*(?:[.!?]|$))"
)


def _without_conflicting_gloss(
    ipa: LayoutNote, bucket: Sequence[LayoutNote], part: LayoutPart, text: str,
) -> LayoutNote:
    if not ipa.is_standalone_ipa or not ipa.body or not ipa.term or ipa.source_span is None:
        return ipa
    start, end = ipa.source_span
    word = rf"(?<!\w){re.escape(ipa.term)}(?!\w)"
    gloss = " ".join(ipa.body[0].strip(" «»\"“”„'’").casefold().split())
    rejection = re.compile(
        r"(?:^|(?<=[.!?;]))\s*"
        r"(?:(?:устойчивое\s+)?(?:выражение|оборот|фраза)\s+[«\"“](?P<expression>[^»\"”]+)[»\"”]"
        r"\s+(?:означает|значит)\s+[^.!?;:]+:\s*)?"
        r"(?:(?:здесь|в (?:этом|данном) контексте)\s+)?"
        r"(?:(?:слово|глагол|существительное|прилагательное|наречие)\s+)?"
        rf"[«\"“„']?{word}[»\"”’']?\s+(?:(?:здесь|в данном контексте)\s+)?"
        r"(?:означает|значит|выражает|переда[её]т|усиливает|обозначает)\s+[^.!?;]+?"
        + _REJECTED_GLOSS,
        re.IGNORECASE,
    )
    for note in bucket:
        if note.is_standalone_ipa or note.source_span is None:
            continue
        left, right = note.source_span
        if not part.start <= left <= start < end <= right <= part.end:
            continue
        occurrences = list(re.compile(word, re.IGNORECASE).finditer(text, left, right))
        if len(occurrences) != 1 or occurrences[0].span() != (start, end):
            continue
        for piece in note.body:
            match = rejection.search(piece)
            if match is None or " ".join((match["quoted"] or match["plain"]).casefold().split()) != gloss:
                continue
            if expression := match["expression"]:
                words = r"\s+".join(map(re.escape, expression.split()))
                matches = re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE).finditer(text, left, right)
                if not any(found.start() <= start and end <= found.end() for found in matches):
                    continue
            return replace(ipa, body=())
    return ipa


def _notes_by_part(
    parts: Sequence[LayoutPart],
    notes: Sequence[LayoutNote],
    text: str,
) -> list[list[NumberedNote]]:
    """Bucket notes by owning part and number marked notes from 1 in each part."""
    raw_buckets: list[list[LayoutNote]] = [[] for _ in parts]
    if not parts:
        return []
    for note in notes:
        raw_buckets[_part_index(parts, note.marker_end)].append(note)
    buckets: list[list[NumberedNote]] = []
    for part, bucket in zip(parts, raw_buckets, strict=True):
        numbered = list(_numbered(tuple(_without_conflicting_gloss(note, bucket, part, text) for note in bucket)))
        numbered.sort(key=_note_order)
        buckets.append(numbered)
    return buckets


def _numbered(notes: Sequence[LayoutNote]) -> tuple[NumberedNote, ...]:
    """Assign `1..n` to regular marked notes by increasing marker offset.

    Standalone IPA notes and notes without a marker stay unnumbered.
    """
    marked_regular = sorted(
        (
            index
            for index, note in enumerate(notes)
            if note.marker_end is not None and not note.is_standalone_ipa
        ),
        key=lambda index: (notes[index].marker_end, index),
    )
    regular_numbers = {index: number for number, index in enumerate(marked_regular, start=1)}
    return tuple(
        NumberedNote(regular_numbers.get(index), note) for index, note in enumerate(notes)
    )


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


def _replace_quoted_phrase(match: re.Match[str]) -> str:
    inner = match.group(1)
    first_word = _LEADING_WORD_RE.match(inner)
    stem = first_word.group(0).lower() if first_word is not None else ""
    if stem in _LEADING_CONTRACTION_STEMS:
        return match.group(0)
    if (
        stem in _AMBIGUOUS_LEADING_CONTRACTION_STEMS
        and _CLOSING_POSSESSIVE_OR_ING_RE.search(inner) is not None
    ):
        if inner.lower().endswith("in"):
            return match.group(0)
        next_word = _FOLLOWING_WORD_RE.match(match.string[match.end() :])
        if (
            next_word is not None
            and next_word.group(1).lower() not in _NON_POSSESSIVE_FOLLOWERS
        ):
            return match.group(0)
    return f"‘{inner}’"


def _normalize_english_apostrophes(text: str) -> str:
    """Normalize English apostrophes and multi-word single-quoted phrases while keeping paired `'word'` intact."""
    if "'" not in text:
        return text
    normalized = _INNER_ENGLISH_APOSTROPHE_RE.sub("’", text)
    normalized = _STRAIGHT_SINGLE_QUOTED_PHRASE_RE.sub(_replace_quoted_phrase, normalized)
    return _REMAINING_ENGLISH_APOSTROPHE_RE.sub(
        lambda match: match.group("quoted") if match.group("quoted") is not None else "’",
        normalized,
    )


def _strip_gloss_trailing_period(text: str) -> str:
    """Drop a redundant trailing period from a short translation gloss before a second note piece."""
    stripped = text.strip()
    if not stripped.endswith(".") or stripped.endswith("..") or stripped.endswith("…"):
        return text
    if len(stripped) > 45 or len(stripped.split()) > 6:
        return text
    if any(ch in stripped[:-1] for ch in ".!?…;"):
        return text
    if _GLOSS_ABBREV_END_RE.search(stripped) is not None:
        return text
    return stripped[:-1].rstrip()


def _normalize_display_note(note: LayoutNote, target_language: str | None) -> LayoutNote:
    """Normalize Russian display typography in `term`, `ipa_form`, and `body`, leaving `ipa` intact."""
    if not _is_russian(target_language):
        return note
    normalized_term = (
        None if note.term is None else _normalize_english_apostrophes(note.term)
    )
    normalized_ipa_form = (
        None if note.ipa_form is None else _normalize_english_apostrophes(note.ipa_form)
    )
    is_russian_body = note.body_language is None or _is_russian(note.body_language)
    if is_russian_body:
        normalized_body_list = [
            _normalize_english_apostrophes(
                _normalize_outer_note_quotes(
                    _normalize_display_translation(paragraph, target_language)
                )
            )
            for paragraph in note.body
        ]
    else:
        normalized_body_list = [
            _normalize_english_apostrophes(paragraph.replace("\u00ad", ""))
            for paragraph in note.body
        ]
    if normalized_term is not None and is_russian_body and len(normalized_body_list) >= 2:
        normalized_body_list[0] = _strip_gloss_trailing_period(normalized_body_list[0])
    normalized_body = tuple(normalized_body_list)
    if (
        normalized_term == note.term
        and normalized_ipa_form == note.ipa_form
        and normalized_body == note.body
    ):
        return note
    return replace(
        note,
        term=normalized_term,
        ipa_form=normalized_ipa_form,
        body=normalized_body,
    )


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
