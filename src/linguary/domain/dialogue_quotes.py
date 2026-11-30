"""Pure finite-state parser for dialogue quotation spans across EN/RU typography.

Supports British single quotes (`‘...’`) with mid-word contractions (`Don’t`, `’em`),
plural possessives (`Dursleys’ house`), and colloquial dialect truncations (`gettin’`,
`an’`, `o’`), American curly double quotes (`“...”`), straight double quotes (`"..."`),
and Russian guillemets (`«...»`), including unclosed multi-paragraph or dash-interrupted
direct speech.
"""

from __future__ import annotations

import re
import unicodedata

_OPEN_CURLY_SINGLE = "\u2018"  # ‘
_CLOSE_CURLY_SINGLE = "\u2019"  # ’
_OPEN_CURLY_DOUBLE = "\u201c"  # “
_CLOSE_CURLY_DOUBLE = "\u201d"  # ”
_OPEN_GUILLEMET = "\u00ab"  # «
_CLOSE_GUILLEMET = "\u00bb"  # »
_STRAIGHT_DOUBLE = '"'

_TYPOGRAPHIC_PAIRS: dict[str, str] = {
    _OPEN_CURLY_SINGLE: _CLOSE_CURLY_SINGLE,
    _OPEN_CURLY_DOUBLE: _CLOSE_CURLY_DOUBLE,
    _OPEN_GUILLEMET: _CLOSE_GUILLEMET,
}

_DIALECT_APOSTROPHE_WORDS = frozenset(
    {"an", "ol", "o", "t", "wi", "tha", "ha", "ma", "ye", "ne", "fer", "th"}
)

_REMARK_FOLLOW_WORDS = frozenset(
    {
        # Pronouns introducing an authorial remark
        "he",
        "she",
        "they",
        "it",
        "i",
        "we",
        "you",
        # Subordinators, conjunctions, and prepositions that follow a closed quote
        # rather than a plural possessive noun (e.g. ‘Boys’ if he didn’t say.)
        "if",
        "when",
        "while",
        "as",
        "before",
        "after",
        "until",
        "unless",
        "though",
        "although",
        "because",
        "since",
        "that",
        "and",
        "but",
        "or",
        "so",
        "then",
        "not",
        "without",
        "with",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "of",
        # Reporting / speech verbs
        "said",
        "says",
        "asked",
        "asks",
        "replied",
        "replies",
        "answered",
        "answers",
        "whispered",
        "whispers",
        "shouted",
        "shouts",
        "muttered",
        "mutters",
        "murmured",
        "murmurs",
        "mumbled",
        "mumbles",
        "stammered",
        "stammers",
        "yelled",
        "yells",
        "bellowed",
        "bellows",
        "exclaimed",
        "exclaims",
        "retorted",
        "retorts",
        "snapped",
        "snaps",
        "growled",
        "growls",
        "cried",
        "cries",
        "called",
        "calls",
        "added",
        "adds",
        "admitted",
        "admits",
        "agreed",
        "agrees",
        "announced",
        "announces",
        "barked",
        "barks",
        "begged",
        "begs",
        "began",
        "begins",
        "choked",
        "chokes",
        "chuckled",
        "chuckles",
        "commanded",
        "commands",
        "continued",
        "continues",
        "coughed",
        "coughs",
        "croaked",
        "croaks",
        "demanded",
        "demands",
        "drawled",
        "drawls",
        "explained",
        "explains",
        "finished",
        "finishes",
        "gasped",
        "gasps",
        "giggled",
        "giggles",
        "grinned",
        "grins",
        "groaned",
        "groans",
        "hissed",
        "hisses",
        "insisted",
        "insists",
        "interrupted",
        "interrupts",
        "laughed",
        "laughs",
        "nodded",
        "nods",
        "ordered",
        "orders",
        "panted",
        "pants",
        "pleaded",
        "pleads",
        "promised",
        "promises",
        "repeated",
        "repeats",
        "roared",
        "roars",
        "shrieked",
        "shrieks",
        "sighed",
        "sighs",
        "smiled",
        "smiles",
        "snarled",
        "snarls",
        "snorted",
        "snorts",
        "sobbed",
        "sobs",
        "squeaked",
        "squeaks",
        "suggested",
        "suggests",
        "warned",
        "warns",
    }
)

_NON_POSSESSIVE_S_WORDS = frozenset(
    {"yes", "this", "his", "was", "has", "is", "as", "us", "thus", "plus"}
)

_TRAILING_WORD_RE = re.compile(r"([A-Za-z]+)$")
_NEXT_WORD_RE = re.compile(r"\s+([A-Za-z]+)")


def _is_punctuation(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _can_open_straight_double(text: str, index: int) -> bool:
    return index == 0 or text[index - 1].isspace() or _is_punctuation(text[index - 1])


def _has_later_right_single_before_open(text: str, start: int) -> bool:
    n = len(text)
    for j in range(start, n):
        ch = text[j]
        if ch == _OPEN_CURLY_SINGLE:
            return False
        if ch == _CLOSE_CURLY_SINGLE and not (j + 1 < n and text[j + 1].isalnum()):
            return True
    return False


def _is_right_single_apostrophe_in_open_quote(text: str, index: int) -> bool:
    n = len(text)
    if index + 1 < n and text[index + 1].isalnum():
        return True
    if index == 0 or not text[index - 1].isalnum():
        return False
    if _has_later_right_single_before_open(text, index + 1):
        return True
    word_match = _TRAILING_WORD_RE.search(text[:index])
    if word_match is None:
        return False
    low = word_match.group(1).casefold()
    if (len(low) >= 3 and low.endswith("in")) or low in _DIALECT_APOSTROPHE_WORDS:
        if any(ch.isalpha() for ch in text[index + 1 :]):
            return True
    if len(low) >= 2 and low.endswith("s") and low not in _NON_POSSESSIVE_S_WORDS:
        if index + 1 < n and text[index + 1].isspace():
            next_match = _NEXT_WORD_RE.match(text, index + 1)
            if (
                next_match is not None
                and next_match.group(1).casefold() not in _REMARK_FOLLOW_WORDS
            ):
                return True
    return False


def dialogue_quote_spans(
    text: str,
    *,
    include_unclosed: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Return half-open `(start, end)` spans of dialogue quotations in `text`."""
    if not text:
        return ()
    spans: list[tuple[int, int]] = []
    n = len(text)
    open_char: str | None = None
    open_pos = -1

    for i, ch in enumerate(text):
        if open_char is None:
            if ch in _TYPOGRAPHIC_PAIRS:
                open_char = ch
                open_pos = i
            elif ch == _STRAIGHT_DOUBLE and (i == 0 or not text[i - 1].isalnum()):
                open_char = ch
                open_pos = i
            continue

        expected_close = _TYPOGRAPHIC_PAIRS.get(open_char, _STRAIGHT_DOUBLE)
        if ch != expected_close:
            continue
        if open_char == _OPEN_CURLY_SINGLE and _is_right_single_apostrophe_in_open_quote(text, i):
            continue
        spans.append((open_pos, i + 1))
        open_char = None
        open_pos = -1

    if include_unclosed and open_char is not None:
        can_emit = (
            _can_open_straight_double(text, open_pos)
            if open_char == _STRAIGHT_DOUBLE
            else True
        )
        if can_emit and any(ch.isalpha() for ch in text[open_pos + 1 :]):
            spans.append((open_pos, n))

    return tuple(spans)


def mask_dialogue_quotes(text: str, *, include_unclosed: bool = True) -> str:
    """Replace each dialogue span with spaces of equal length, preserving narrative offsets."""
    spans = dialogue_quote_spans(text, include_unclosed=include_unclosed)
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        parts.append(" " * (end - start))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def strip_dialogue_quotes(text: str, *, include_unclosed: bool = True) -> str:
    """Replace each dialogue span with a single space while preserving authorial narrative."""
    spans = dialogue_quote_spans(text, include_unclosed=include_unclosed)
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        parts.append(" ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def has_dialogue_quotes(text: str, *, include_unclosed: bool = True) -> bool:
    """Return True if `text` contains at least one dialogue quotation span."""
    return bool(dialogue_quote_spans(text, include_unclosed=include_unclosed))
