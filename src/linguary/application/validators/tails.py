"""Normalization of false truncation signals and guillemet ellipsis spacing."""

import re


_COLON_DASH = re.compile(r":\s*[—–-]\s*((?:</i>\s*)?)$")
_EXTRA_DOTS = re.compile(r"\.{4,}\s*((?:</i>\s*)?)$")
_GUILLEMET_ELLIPSIS = re.compile(
    r"»[^\S\n]+(…|\.\.\.(?!\.))(?=(?:</i>)?\s*(?:<i>)?«|\s*(?:</i>)?\s*$)"
)


def normalized_tail(text: str) -> str:
    """Removes trailing dash after a colon, collapses 4+ dots, and tightens roll-call/trailing `» …`."""
    text = _COLON_DASH.sub(r":\1", text)
    text = _EXTRA_DOTS.sub(r"…\1", text)
    return _GUILLEMET_ELLIPSIS.sub(r"»\1", text)


__all__ = ["normalized_tail"]
