"""Pure sentence boundary splitter and quote/italic balance helpers for layout.

Lives in `application/layout` with zero dependencies on `adapters/`, `web/`, `cli/`,
or third-party libraries. Supports aligned EN/RU sentence splitting for long translated
paragraphs, footnote markers `[^N]`, British single quotes and colloquial apostrophes,
Russian direct speech and abbreviations, and inline `<i>...</i>` emphasis tags.
"""

from __future__ import annotations

import re

_OPEN_GUILLEMET = "\u00ab"  # «
_CLOSE_GUILLEMET = "\u00bb"  # »
_OPEN_CURLY_DOUBLE = "\u201c"  # “
_CLOSE_CURLY_DOUBLE = "\u201d"  # ”
_OPEN_CURLY_SINGLE = "\u2018"  # ‘
_CLOSE_CURLY_SINGLE = "\u2019"  # ’

_CLOSING_QUOTE_CHARS = frozenset({'"', "'", _CLOSE_CURLY_DOUBLE, _CLOSE_CURLY_SINGLE, _CLOSE_GUILLEMET, "\u203a"})
_OPENING_START_CHARS = frozenset({'"', "'", _OPEN_CURLY_DOUBLE, _OPEN_CURLY_SINGLE, _OPEN_GUILLEMET, "\u2039", "(", "["})
_DASH_CHARS = frozenset({"—", "–", "-"})

#: Footnote reference marker (`[^1]`, `[^12]`).
_FOOTNOTE_MARKER_RE = re.compile(r"\[\^\d+\]")

#: Optional inline italic tags (case-insensitive).
_OPEN_ITALIC_RE = re.compile(r"<[iI]>")
_ITALIC_TAG_RE = re.compile(r"</?[iI]>")

#: Candidate sentence boundary: terminal punctuation, optional closing quotes/brackets/
#: footnote markers/`</i>`, followed by whitespace.
_CANDIDATE_PATTERN = re.compile(
    r"""
    (?P<term>\.\.\.+|…|[.!?]+)
    (?P<close>(?:["'\u201d\u2019\u00bb\u203a)\]]|</[iI]>|[ ]?\[\^\d+\])*)
    (?P<space>\s+)
    """,
    re.VERBOSE,
)

_DASH_FOLLOW_RE = re.compile(r"[—–-]+\s*(?:<[iI]>)*([^\s])")
_LATIN_WORD_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–-])([A-Za-z]+(?:\.[A-Za-z]+)*)$")
_LATIN_INITIAL_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–-])([A-Z])$")
_LATIN_NEXT_INITIAL_RE = re.compile(r"[A-Z]\.")

_RU_WORD_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–-])([А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*)$")
_RU_INITIAL_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–-])([А-ЯЁ])$")
_RU_NEXT_INITIAL_RE = re.compile(r"[А-ЯЁ]\.")
_RU_TE_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–,;-])т\.\s*е$", re.IGNORECASE)
_RU_TD_TP_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–,;-])т\.\s*[дп]$", re.IGNORECASE)
_RU_I_DR_RE = re.compile(r"(?:^|[\s\"'\u201c\u2018\u00ab(\[>—–,;-])и\s+др$", re.IGNORECASE)

_WORD_BEFORE_APOSTROPHE_RE = re.compile(r"([A-Za-z]+)$")

_EN_ABBREVIATIONS = frozenset(
    {
        # Honorifics and titles
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "sr",
        "jr",
        "rev",
        "gen",
        "col",
        "capt",
        "sgt",
        "lt",
        "maj",
        "hon",
        "esq",
        "mme",
        "mlle",
        "messrs",
        "pres",
        "gov",
        "sen",
        "rep",
        "sir",
        "lord",
        "lady",
        # Common abbreviations
        "etc",
        "ltd",
        "inc",
        "co",
        "corp",
        "vol",
        "vols",
        "ch",
        "chap",
        "sec",
        "e.g",
        "i.e",
        "vs",
        "v",
        "no",
        "nos",
        "p",
        "pp",
        "a.m",
        "p.m",
        "viz",
        "al",
        "ca",
        "cf",
        "ibid",
        "op",
        "cit",
        "ed",
        "eds",
        "fig",
        "figs",
        "dept",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "u.s",
        "u.k",
        "e.u",
        "u.s.a",
    }
)

_RU_ABBREVIATIONS = frozenset(
    {
        "г",
        "г-н",
        "г-жа",
        "св",
        "проф",
        "д-р",
        "м-р",
        "м-с",
        "тыс",
        "млн",
        "им",
        "ул",
        "д",
        "кв",
        "стр",
        "гл",
        "см",
        "дж",
    }
)

_EN_ATTRIBUTION_PATTERN = re.compile(
    r"(?:(?:Mr|Mrs|Ms|Dr|Prof|Sir|Lord|Lady)\.?\s+)?"
    r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+([a-z]+)\b"
)

_EN_ATTRIBUTION_VERBS = frozenset(
    {
        "added",
        "adds",
        "admitted",
        "admits",
        "agreed",
        "agrees",
        "announced",
        "announces",
        "answered",
        "answers",
        "asked",
        "asks",
        "barked",
        "barks",
        "began",
        "begins",
        "bellowed",
        "bellows",
        "breathed",
        "breathes",
        "called",
        "calls",
        "chorused",
        "choruses",
        "chuckled",
        "chuckles",
        "continued",
        "continues",
        "corrected",
        "corrects",
        "cried",
        "cries",
        "declared",
        "declares",
        "demanded",
        "demands",
        "exclaimed",
        "exclaims",
        "explained",
        "explains",
        "gasped",
        "gasps",
        "groaned",
        "groans",
        "growled",
        "growls",
        "hissed",
        "hisses",
        "inquired",
        "inquires",
        "insisted",
        "insists",
        "interrupted",
        "interrupts",
        "laughed",
        "laughs",
        "moaned",
        "moans",
        "mumbled",
        "mumbles",
        "murmured",
        "murmurs",
        "muttered",
        "mutters",
        "observed",
        "observes",
        "panted",
        "pants",
        "promised",
        "promises",
        "protested",
        "protests",
        "remarked",
        "remarks",
        "reminded",
        "reminds",
        "repeated",
        "repeats",
        "replied",
        "replies",
        "returned",
        "returns",
        "roared",
        "roars",
        "said",
        "says",
        "screamed",
        "screams",
        "shouted",
        "shouts",
        "shrieked",
        "shrieks",
        "sighed",
        "sighs",
        "snapped",
        "snaps",
        "snarled",
        "snarls",
        "snorted",
        "snorts",
        "spoke",
        "speaks",
        "stammered",
        "stammers",
        "suggested",
        "suggests",
        "thinks",
        "thought",
        "warned",
        "warns",
        "whispered",
        "whispers",
        "yelled",
        "yells",
    }
)

_DIALECT_APOSTROPHE_WORDS = frozenset({"an", "ol", "o", "t", "wi", "tha", "ha", "ma", "ye", "ne"})


def has_balanced_guillemets(text: str) -> bool:
    """Return True when `«` and `»` are properly nested and balanced."""
    depth = 0
    for ch in text:
        if ch == _OPEN_GUILLEMET:
            depth += 1
        elif ch == _CLOSE_GUILLEMET:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def has_balanced_italics(text: str) -> bool:
    """Return True when inline `<i>` and `</i>` tags are properly nested and balanced."""
    depth = 0
    for match in _ITALIC_TAG_RE.finditer(text):
        if match.group(0).startswith("</"):
            depth -= 1
            if depth < 0:
                return False
        else:
            depth += 1
    return depth == 0


def has_balanced_quotes(text: str) -> bool:
    """Return True when `«»`, `“”`, `‘’`, and `"` are balanced.

    Distinguishes mid-word, leading, possessive (`Dursleys’`), and colloquial
    (`rabbitin’`) apostrophes from closing British single quotes.
    """
    closers_ahead = _right_single_closers_ahead(text)
    guillemets = 0
    curly_double = 0
    straight_double_open = False
    curly_single = 0
    for i, ch in enumerate(text):
        if ch == _OPEN_GUILLEMET:
            guillemets += 1
        elif ch == _CLOSE_GUILLEMET:
            guillemets -= 1
            if guillemets < 0:
                return False
        elif ch == _OPEN_CURLY_DOUBLE:
            curly_double += 1
        elif ch == _CLOSE_CURLY_DOUBLE:
            curly_double -= 1
            if curly_double < 0:
                return False
        elif ch == '"':
            straight_double_open = not straight_double_open
        elif ch == _OPEN_CURLY_SINGLE:
            curly_single += 1
        elif ch == _CLOSE_CURLY_SINGLE:
            if _is_right_single_apostrophe(text, i, curly_single, closers_ahead[i]):
                continue
            curly_single -= 1
            if curly_single < 0:
                return False
    return (
        guillemets == 0
        and curly_double == 0
        and not straight_double_open
        and curly_single == 0
    )


def split_aligned_sentence_spans(
    text: str, *, language: str
) -> tuple[tuple[int, int], ...]:
    """Split `text` into contiguous half-open `[start, end)` sentence spans.

    Concatenating `text[start:end]` reproduces `text` verbatim without gaps.
    Never splits inside footnote markers `[^N]`, open quotes (`«»`, `“”`, `‘’`, `"`),
    or open inline `<i>...</i>` tags; supports optional `</i>` / `<i>` right at
    sentence boundaries.
    """
    if not text:
        return ()

    lang = _normalize_language(language)
    balanced_before = _zero_depth_before(text)
    split_points: list[int] = []

    for match in _CANDIDATE_PATTERN.finditer(text):
        term = match.group("term")
        close = match.group("close")
        next_start = match.end("space")

        if next_start >= len(text):
            continue

        if not balanced_before[next_start]:
            continue

        look_pos = _skip_open_italics(text, next_start)
        if look_pos >= len(text):
            continue

        if _FOOTNOTE_MARKER_RE.match(text, look_pos):
            continue

        if not _valid_next_sentence_start(text, look_pos):
            continue

        if term == "." and _is_protected_period(text, match.start("term"), look_pos, lang):
            continue

        if _is_dialogue_attribution(text, term=term, close=close, look_pos=look_pos, lang=lang):
            continue

        split_points.append(next_start)

    boundaries = [0, *split_points, len(text)]
    return tuple((boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1))


def _normalize_language(language: str) -> str:
    return language.strip().lower().split("-")[0].split("_")[0]


def _right_single_closers_ahead(text: str) -> list[int]:
    """Count subsequent non-mid-word `’` chars before the next `‘` for every index."""
    n = len(text)
    counts = [0] * n
    count = 0
    for i in range(n - 1, -1, -1):
        counts[i] = count
        ch = text[i]
        if ch == _OPEN_CURLY_SINGLE:
            count = 0
        elif ch == _CLOSE_CURLY_SINGLE:
            if not (i + 1 < n and text[i + 1].isalnum()):
                count += 1
    return counts


def _is_word_final_apostrophe_stem(word: str) -> bool:
    low = word.lower()
    if len(low) >= 2 and low.endswith("s"):
        return True
    if len(low) >= 4 and low.endswith("in"):
        return True
    return low in _DIALECT_APOSTROPHE_WORDS


def _is_right_single_apostrophe(
    text: str, index: int, single_depth: int, closers_ahead: int
) -> bool:
    """Return True if `text[index]` (`’`) acts as an apostrophe rather than a closing quote."""
    if index + 1 < len(text) and text[index + 1].isalnum():
        return True
    if index == 0 or not text[index - 1].isalnum():
        return False
    word_match = _WORD_BEFORE_APOSTROPHE_RE.search(text[:index])
    if word_match is None or not _is_word_final_apostrophe_stem(word_match.group(1)):
        return False
    if single_depth == 0:
        return True
    return closers_ahead >= single_depth


def _zero_depth_before(text: str) -> list[bool]:
    """Build a boolean table where `table[pos]` is True iff all quote/italic depths are 0 before `pos`."""
    n = len(text)
    closers_ahead = _right_single_closers_ahead(text)
    italic_deltas: dict[int, int] = {}
    for m in _ITALIC_TAG_RE.finditer(text):
        italic_deltas[m.end()] = -1 if m.group(0).startswith("</") else 1

    table = [False] * (n + 1)
    guillemets = 0
    curly_double = 0
    straight_double_open = False
    curly_single = 0
    italics = 0

    for i in range(n):
        if i in italic_deltas:
            italics += italic_deltas[i]
        table[i] = (
            guillemets == 0
            and curly_double == 0
            and not straight_double_open
            and curly_single == 0
            and italics == 0
        )
        ch = text[i]
        if ch == _OPEN_GUILLEMET:
            guillemets += 1
        elif ch == _CLOSE_GUILLEMET:
            guillemets -= 1
        elif ch == _OPEN_CURLY_DOUBLE:
            curly_double += 1
        elif ch == _CLOSE_CURLY_DOUBLE:
            curly_double -= 1
        elif ch == '"':
            straight_double_open = not straight_double_open
        elif ch == _OPEN_CURLY_SINGLE:
            curly_single += 1
        elif ch == _CLOSE_CURLY_SINGLE:
            if not _is_right_single_apostrophe(text, i, curly_single, closers_ahead[i]):
                curly_single -= 1

    if n in italic_deltas:
        italics += italic_deltas[n]
    table[n] = (
        guillemets == 0
        and curly_double == 0
        and not straight_double_open
        and curly_single == 0
        and italics == 0
    )
    return table


def _skip_open_italics(text: str, pos: int) -> int:
    while True:
        match = _OPEN_ITALIC_RE.match(text, pos)
        if match is None:
            return pos
        pos = match.end()


def _valid_next_sentence_start(text: str, look_pos: int) -> bool:
    next_char = text[look_pos]
    if next_char in _DASH_CHARS:
        after_dash = _DASH_FOLLOW_RE.match(text, look_pos)
        if after_dash is None:
            return False
        ch_after = after_dash.group(1)
        if ch_after.islower():
            return False
        return ch_after.isupper() or ch_after.isdigit() or ch_after in _OPENING_START_CHARS
    if next_char.islower():
        return False
    return next_char.isupper() or next_char.isdigit() or next_char in _OPENING_START_CHARS


def _is_protected_period(
    text: str, dot_pos: int, look_pos: int, lang: str
) -> bool:
    prefix = text[max(0, dot_pos - 64) : dot_pos]
    if lang == "ru":
        return _is_ru_protected_period(prefix, text, look_pos)
    if lang == "en":
        return _is_en_protected_period(prefix, text, look_pos)
    return _is_en_protected_period(prefix, text, look_pos) or _is_ru_protected_period(
        prefix, text, look_pos
    )


def _is_en_protected_period(prefix: str, text: str, look_pos: int) -> bool:
    word_match = _LATIN_WORD_RE.search(prefix)
    if word_match is not None and word_match.group(1).lower() in _EN_ABBREVIATIONS:
        return True
    initial_match = _LATIN_INITIAL_RE.search(prefix)
    if initial_match is not None:
        letter = initial_match.group(1)
        if letter == "I":
            return _LATIN_NEXT_INITIAL_RE.match(text, look_pos) is not None
        return text[look_pos].isupper() and "A" <= text[look_pos] <= "Z"
    return False


def _is_ru_protected_period(prefix: str, text: str, look_pos: int) -> bool:
    # "т. д." / "т. п." MUST NOT suppress a sentence boundary before a capitalized new sentence.
    if _RU_TD_TP_RE.search(prefix) is not None:
        return False
    if _RU_TE_RE.search(prefix) is not None or _RU_I_DR_RE.search(prefix) is not None:
        return True
    word_match = _RU_WORD_RE.search(prefix)
    if word_match is not None and word_match.group(1).lower() in _RU_ABBREVIATIONS:
        return True
    initial_match = _RU_INITIAL_RE.search(prefix)
    if initial_match is not None:
        letter = initial_match.group(1)
        if letter == "Я":
            return _RU_NEXT_INITIAL_RE.match(text, look_pos) is not None
        ch = text[look_pos]
        return ch.isupper() and ("А" <= ch <= "Я" or ch == "Ё")
    return False


def _is_dialogue_attribution(
    text: str, *, term: str, close: str, look_pos: int, lang: str
) -> bool:
    if lang == "ru":
        return False
    if term == ".":
        return False
    if not close or not any(ch in _CLOSING_QUOTE_CHARS for ch in close):
        return False
    attr_match = _EN_ATTRIBUTION_PATTERN.match(text[look_pos : look_pos + 64])
    if attr_match is None:
        return False
    return attr_match.group(1).lower() in _EN_ATTRIBUTION_VERBS


__all__ = [
    "has_balanced_guillemets",
    "has_balanced_italics",
    "has_balanced_quotes",
    "split_aligned_sentence_spans",
]
