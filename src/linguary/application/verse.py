"""Pure verse stanza detection helpers for prose and explicit poem blocks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from linguary.domain import BlockType, DocumentBlock, InlineAnnotationType
from linguary.domain.dialogue_quotes import dialogue_quote_spans

_VERSE_TERMINAL_PUNCT_RE = re.compile(r"""[.!?…:][”"’'»)\]]*\s*$""")
_VERSE_CLOSURE_PUNCT_RE = re.compile(r"""[.!?…][”"’'»)\]]*\s*$""")
_VERSE_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-•*–—]|\d+[.)])\s+")
_VERSE_CARDINAL_START_RE = re.compile(
    r"^\s*(?:one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)
_VERSE_OPENING_QUOTES = '‘“"\'«'
_VERSE_CLOSING_QUOTES = '’”"\'»'
_VERSE_QUOTE_PAIRS = {"‘": "’", "“": "”"}
_VERSE_DASH_END_RE = re.compile(r"[—–-]\s*$")
_VERSE_SPEECH_VERB_RE = re.compile(
    r"\b(?:said|asked|replied|answered|whispered|shouted|muttered|"
    r"murmured|mumbled|stammered|yelled|bellowed|exclaimed|retorted|snapped|growled)\b",
    re.IGNORECASE,
)
_VERSE_TAIL_MAX_LEN = 80
_VERSE_TAIL_MAX_BLOCKS = 4
_VERSE_IMPLICIT_TYPES = frozenset({BlockType.PARAGRAPH, BlockType.QUOTE})
_VERSE_LETTER_LINE_RE = re.compile(
    r"^\s*[‘“\"'«]*(?:"
    r"(?i:(?:my\s+)?dear)\s+[A-ZА-ЯЁ][^.!?\n]{0,40},\s*[’”\"'»]*$"
    r"|(?i:yours(?:\s+(?:sincerely|faithfully|truly|affectionately|ever))?"
    r"|sincerely|best\s+wishes|kind\s+regards|warm\s+regards"
    r"|(?:with\s+)?love|all\s+my\s+love)\s*,"
    r")"
)
_VERSE_WORD_RE = re.compile(
    r"[A-Za-z\u00C0-\u024FА-Яа-яЁё]+(?:['’-][A-Za-z\u00C0-\u024FА-Яа-яЁё]+)*"
)


def _strip_leading_quotes(text: str) -> str:
    return text.lstrip().lstrip(_VERSE_OPENING_QUOTES).lstrip()


def _starts_with_upper_verse(text: str) -> bool:
    stripped = _strip_leading_quotes(text)
    for ch in stripped:
        if ch.isalpha():
            return ch.isupper()
    return False


def _is_closed_dialogue_line(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[0] in _VERSE_OPENING_QUOTES and stripped[-1] in _VERSE_CLOSING_QUOTES:
        return True
    quotes = dialogue_quote_spans(stripped, include_unclosed=False)
    if quotes and quotes[-1][1] < len(stripped):
        tail = stripped[quotes[-1][1] :].strip()
        if tail and any(ch.isalpha() for ch in tail):
            return True
    return False


def _is_full_block_italic(block: DocumentBlock) -> bool:
    text = block.text
    first = next((i for i, ch in enumerate(text) if not ch.isspace()), None)
    if first is None:
        return False
    last = next((i for i in range(len(text) - 1, -1, -1) if not text[i].isspace()), first) + 1
    return any(
        ann.type is InlineAnnotationType.ITALIC and ann.start <= first and ann.end >= last
        for ann in block.inline_annotations
    )


def _is_verse_line_candidate(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _VERSE_LIST_PREFIX_RE.match(stripped):
        return False
    if _is_closed_dialogue_line(stripped):
        return False
    words = _VERSE_WORD_RE.findall(stripped)
    if not (2 <= len(words) <= 15):
        return False
    internal = stripped[:-1]
    breaks = len(re.findall(r"[.!?…]\s+[A-ZА-ЯЁ]", internal))
    return breaks <= 1


def _is_verse_paragraph_candidate(block: DocumentBlock) -> bool:
    if block.type not in _VERSE_IMPLICIT_TYPES or "\n" in block.text:
        return False
    return _is_verse_line_candidate(block.text)


def _has_speech_verb(text: str) -> bool:
    return _VERSE_SPEECH_VERB_RE.search(text) is not None


def _is_single_quote_apostrophe(text: str, idx: int) -> bool:
    if text[idx] != "’":
        return False
    if idx + 1 < len(text) and text[idx + 1].isalnum():
        return True
    if idx > 0 and text[idx - 1].isalnum():
        tail = text[idx + 1 :]
        if not tail.strip():
            word_match = re.search(r"[A-Za-z]+$", text[:idx])
            if (
                word_match is not None
                and len(word_match.group(0)) >= 3
                and word_match.group(0).casefold().endswith("in")
            ):
                return True
            return False
        if tail[0] in ".!?…,:;)]}":
            return False
        return True
    return False


def _advance_quote_stack(text: str, stack: list[str]) -> None:
    for idx, ch in enumerate(text):
        if ch in _VERSE_QUOTE_PAIRS:
            stack.append(ch)
        elif stack and ch == _VERSE_QUOTE_PAIRS[stack[-1]]:
            if ch == "’" and _is_single_quote_apostrophe(text, idx):
                continue
            stack.pop()


def _unclosed_quote_opener_texts(texts: Sequence[str]) -> str | None:
    stack: list[str] = []
    for text in texts:
        _advance_quote_stack(text.strip(), stack)
    return stack[0] if stack else None


def _has_lowercase_prose_ratio_texts(texts: Sequence[str]) -> bool:
    non_initial_alpha = 0
    non_initial_lower = 0
    for text in texts:
        tokens = _VERSE_WORD_RE.findall(text)
        for token in tokens[1:]:
            if len(token) > 1:
                non_initial_alpha += 1
                if token[0].islower():
                    non_initial_lower += 1
    return non_initial_alpha > 0 and non_initial_lower * 2 > non_initial_alpha


def _is_valid_implicit_verse_texts(
    texts: Sequence[str],
    *,
    all_italic: bool,
    core_len: int | None = None,
) -> bool:
    core = texts if core_len is None else texts[:core_len]
    if len(core) < 3:
        return False
    if any(_VERSE_LETTER_LINE_RE.match(text) for text in texts):
        return False
    if not _has_lowercase_prose_ratio_texts(texts):
        return False
    final_closed = _VERSE_CLOSURE_PUNCT_RE.search(texts[-1]) is not None
    if not final_closed and not all_italic:
        return False
    cardinal_starts = sum(1 for text in texts if _VERSE_CARDINAL_START_RE.match(text))
    if cardinal_starts * 2 >= len(texts):
        return False
    if not final_closed and sum(1 for text in texts if "(" in text and ")" in text) * 2 >= len(texts):
        return False
    non_final = len(core) - 1
    enjambed_caps = 0
    for index in range(non_final):
        cur_text = core[index].strip()
        next_text = core[index + 1].strip()
        if (
            _VERSE_TERMINAL_PUNCT_RE.search(cur_text) is None
            and _starts_with_upper_verse(next_text)
        ):
            enjambed_caps += 1
    return enjambed_caps >= 2 and enjambed_caps * 2 >= non_final


def _is_valid_implicit_verse_run(
    run: Sequence[DocumentBlock],
    *,
    core_len: int | None = None,
) -> bool:
    return _is_valid_implicit_verse_texts(
        tuple(block.text for block in run),
        all_italic=all(_is_full_block_italic(block) for block in run),
        core_len=core_len,
    )


def _is_quoted_couplet_texts(t1: str, t2: str) -> bool:
    if (
        len(t1) > 100
        or len(t2) > 100
        or _has_speech_verb(t1)
        or _has_speech_verb(t2)
    ):
        return False
    opener = t1[0]
    if (
        opener not in _VERSE_QUOTE_PAIRS
        or _unclosed_quote_opener_texts((t1,)) != opener
        or _VERSE_TERMINAL_PUNCT_RE.search(t1) is not None
        or _VERSE_DASH_END_RE.search(t1) is not None
    ):
        return False
    expected_closer = _VERSE_QUOTE_PAIRS[opener]
    return (
        t2[0] not in _VERSE_OPENING_QUOTES
        and _starts_with_upper_verse(t2)
        and t2.endswith(expected_closer)
        and _VERSE_CLOSURE_PUNCT_RE.search(t2) is not None
        and _unclosed_quote_opener_texts((t1, t2)) is None
        and _has_lowercase_prose_ratio_texts((t1, t2))
    )


def is_multiline_verse_block(block: DocumentBlock) -> bool:
    """Whether a single PARAGRAPH/QUOTE block with `\\n` line breaks is a verse stanza."""
    if block.type not in _VERSE_IMPLICIT_TYPES or "\n" not in block.text:
        return False
    lines = tuple(stripped for raw in block.text.splitlines() if (stripped := raw.strip()))
    if len(lines) < 2 or not all(_is_verse_line_candidate(line) for line in lines):
        return False
    if len(lines) == 2:
        return _is_quoted_couplet_texts(lines[0], lines[1])
    all_italic = _is_full_block_italic(block)
    if _is_valid_implicit_verse_texts(lines, all_italic=all_italic):
        return True
    enjambed = [
        i for i in range(len(lines) - 1) if _is_enjambed_pair(lines[i], lines[i + 1])
    ]
    if len(enjambed) < 2 or enjambed[0] != 0:
        return False
    core_len = enjambed[-1] + 2
    tail = lines[core_len:]
    if not (0 < len(tail) <= _VERSE_TAIL_MAX_BLOCKS) or core_len < 3:
        return False
    if any(len(line) > _VERSE_TAIL_MAX_LEN or _has_speech_verb(line) for line in tail):
        return False
    if (
        _unclosed_quote_opener_texts(lines[:core_len]) is None
        or _unclosed_quote_opener_texts(lines) is not None
    ):
        return False
    return _is_valid_implicit_verse_texts(lines, all_italic=all_italic, core_len=core_len)


def _is_enjambed_pair(first_text: str, second_text: str) -> bool:
    return (
        _VERSE_TERMINAL_PUNCT_RE.search(first_text.strip()) is None
        and _starts_with_upper_verse(second_text.strip())
    )


def _extract_implicit_verse_subruns(
    strip: Sequence[DocumentBlock],
) -> list[tuple[DocumentBlock, ...]]:
    """Trim leading/trailing prose paragraphs around enjambed verse lines inside a strip."""
    if len(strip) < 3 or any(_VERSE_LETTER_LINE_RE.match(block.text) for block in strip):
        return []
    enjambed_indices = [
        i for i in range(len(strip) - 1)
        if _is_enjambed_pair(strip[i].text, strip[i + 1].text)
    ]
    if len(enjambed_indices) < 2:
        return []
    groups: list[tuple[int, int]] = []
    cur_start = enjambed_indices[0]
    cur_end = enjambed_indices[0] + 1
    for idx in enjambed_indices[1:]:
        if idx <= cur_end + 1:
            cur_end = idx + 1
        elif idx <= cur_end + 3 and all(
            _is_verse_paragraph_candidate(strip[k]) and not _has_speech_verb(strip[k].text)
            for k in range(cur_end + 1, idx)
        ):
            cur_end = idx + 1
        else:
            groups.append((cur_start, cur_end))
            cur_start = idx
            cur_end = idx + 1
    groups.append((cur_start, cur_end))
    result: list[tuple[DocumentBlock, ...]] = []
    last_emitted_end = -1
    for start_idx, end_idx in groups:
        if start_idx <= last_emitted_end:
            continue
        core = tuple(strip[start_idx:end_idx + 1])
        extended_candidate: tuple[DocumentBlock, ...] | None = None
        extended_end = end_idx
        stack: list[str] = []
        for block in core:
            _advance_quote_stack(block.text.strip(), stack)
        if stack:
            tail_limit = min(len(strip), end_idx + 1 + _VERSE_TAIL_MAX_BLOCKS)
            for tail_idx in range(end_idx + 1, tail_limit):
                tail_block = strip[tail_idx]
                tail_text = tail_block.text.strip()
                if (
                    len(tail_text) > _VERSE_TAIL_MAX_LEN
                    or not _is_verse_paragraph_candidate(tail_block)
                    or _has_speech_verb(tail_text)
                ):
                    break
                _advance_quote_stack(tail_text, stack)
                if not stack:
                    candidate = tuple(strip[start_idx:tail_idx + 1])
                    if _is_valid_implicit_verse_run(candidate, core_len=len(core)):
                        extended_candidate = candidate
                        extended_end = tail_idx
                    break
        if extended_candidate is not None:
            result.append(extended_candidate)
            last_emitted_end = extended_end
        elif _is_valid_implicit_verse_run(core):
            result.append(core)
            last_emitted_end = end_idx
    return result


def _detect_implicit_couplets(
    ordered: Sequence[DocumentBlock],
    covered_ids: frozenset[str],
) -> list[tuple[DocumentBlock, ...]]:
    """Detect strict 2-line quoted verse couplets outside longer stanzas."""
    couplets: list[tuple[DocumentBlock, ...]] = []
    n = len(ordered)
    index = 0
    while index + 1 < n:
        first = ordered[index]
        second = ordered[index + 1]
        if (
            first.id in covered_ids
            or second.id in covered_ids
            or second.order != first.order + 1
            or first.type is not second.type
            or not _is_verse_paragraph_candidate(first)
            or not _is_verse_paragraph_candidate(second)
            or _is_full_block_italic(first) is not _is_full_block_italic(second)
        ):
            index += 1
            continue
        t1 = first.text.strip()
        t2 = second.text.strip()
        if not _is_quoted_couplet_texts(t1, t2):
            index += 1
            continue
        couplets.append((first, second))
        index += 2
    return couplets


def detect_verse_stanza_runs(
    blocks: Sequence[DocumentBlock],
) -> tuple[tuple[DocumentBlock, ...], ...]:
    """Detect verse stanzas (explicit POEM, multiline blocks, or enjambed PARAGRAPH/QUOTE runs)."""
    ordered = tuple(sorted(blocks, key=lambda block: block.order))
    runs: list[tuple[DocumentBlock, ...]] = []
    n = len(ordered)
    index = 0
    while index < n:
        block = ordered[index]
        if block.type is BlockType.POEM:
            end = index + 1
            while (
                end < n
                and ordered[end].type is BlockType.POEM
                and ordered[end].order == ordered[end - 1].order + 1
            ):
                end += 1
            if end - index >= 2:
                runs.append(tuple(ordered[index:end]))
            index = end
            continue
        if is_multiline_verse_block(block):
            italic_flag = _is_full_block_italic(block)
            end = index + 1
            while (
                end < n
                and ordered[end].order == ordered[end - 1].order + 1
                and ordered[end].type is block.type
                and is_multiline_verse_block(ordered[end])
                and _is_full_block_italic(ordered[end]) is italic_flag
            ):
                end += 1
            runs.append(tuple(ordered[index:end]))
            index = end
            continue
        if _is_verse_paragraph_candidate(block):
            italic_flag = _is_full_block_italic(block)
            end = index + 1
            while (
                end < n
                and ordered[end].order == ordered[end - 1].order + 1
                and ordered[end].type is block.type
                and _is_verse_paragraph_candidate(ordered[end])
                and _is_full_block_italic(ordered[end]) is italic_flag
            ):
                end += 1
            runs.extend(_extract_implicit_verse_subruns(ordered[index:end]))
            index = end
            continue
        index += 1
    covered_ids = frozenset(block.id for run in runs for block in run)
    couplets = _detect_implicit_couplets(ordered, covered_ids)
    if couplets:
        runs.extend(couplets)
        runs.sort(key=lambda run: run[0].order)
    return tuple(runs)


__all__ = ["detect_verse_stanza_runs", "is_multiline_verse_block"]
