"""Pure domain contract for safe inline italic markup (`<i>…</i>`).

Only literal balanced `<i>` and `</i>` tags without attributes, nesting, empty spans,
or embedded line breaks are permitted in translated text. Mathematical comparisons
in prose such as ``x < y`` or ``2 < 3`` are preserved without false rejections.
"""

from __future__ import annotations

import re

#: HTML/XML-like tag pattern (does not match prose math like `x < y и y > z`).
_HTML_LIKE_TAG_RE = re.compile(r"<(?:/\s*)?[A-Za-z!/?][^>]*>")

#: Unclosed or truncated `<i` / `</i` tag fragment without a closing `>`.
_UNCLOSED_ITALIC_TAG_RE = re.compile(r"<(?:/\s*)?i\b", re.IGNORECASE)

#: Exact permitted inline italic tags.
_ITALIC_TAG_RE = re.compile(r"</?i>")


def strip_inline_italics(text: str) -> str:
    """Removes all literal `<i>` and `</i>` tags from `text`."""
    if "<i>" not in text and "</i>" not in text:
        return text
    return text.replace("<i>", "").replace("</i>", "")


def validate_inline_italics(text: str) -> str | None:
    """Returns a Russian validation error message if `text` has invalid markup, or `None`."""
    depth = 0
    open_end = -1
    for match in _HTML_LIKE_TAG_RE.finditer(text):
        tag = match.group(0)
        if tag == "<i>":
            if depth != 0:
                return "вложенный тег <i> запрещён: используй только плоские парные <i>…</i>"
            depth = 1
            open_end = match.end()
        elif tag == "</i>":
            if depth == 0:
                return "лишний закрывающий тег </i> без открывающего <i>"
            inner = text[open_end : match.start()]
            if "\n" in inner or "\r" in inner:
                return "тег <i>…</i> не может пересекать перенос строки"
            if not inner.strip():
                return "пустой или пробельный тег <i>…</i> запрещён"
            depth = 0
            open_end = -1
        else:
            return (
                f"недопустимый HTML-тег {tag!r}: разрешены только парные <i> и </i> без атрибутов"
            )
    if depth != 0:
        return "незакрытый тег <i>: каждый <i> должен закрываться парным </i>"
    if _UNCLOSED_ITALIC_TAG_RE.search(strip_inline_italics(text)) is not None:
        return "незакрытый или искажённый тег курсива <i>"
    return None


def parse_inline_italic_runs(text: str) -> tuple[tuple[str, bool], ...]:
    """Splits `text` into non-empty `(chunk, is_italic)` pairs; fail-closed on invalid markup."""
    if not text:
        return ()
    if validate_inline_italics(text) is not None:
        cleaned = strip_inline_italics(text)
        return ((cleaned, False),) if cleaned else ()
    runs: list[tuple[str, bool]] = []
    pos = 0
    in_italic = False
    for match in _ITALIC_TAG_RE.finditer(text):
        if match.start() > pos:
            runs.append((text[pos : match.start()], in_italic))
        in_italic = match.group(0) == "<i>"
        pos = match.end()
    if pos < len(text):
        runs.append((text[pos:], in_italic))
    return tuple(runs)


__all__ = [
    "parse_inline_italic_runs",
    "strip_inline_italics",
    "validate_inline_italics",
]
