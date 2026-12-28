"""Counting concept occurrences in the source text of a book."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from linguary.application.context_builder import textual_blocks
from linguary.domain import CanonicalDocument, glossary_key


def _spelling_pattern(spelling: str) -> re.Pattern[str]:
    """Word-bounded regex matching `spelling` and regular English plurals of its final token."""
    prefix, sep, last = spelling.rpartition(" ")
    if len(last) >= 3 and last.isascii() and last.isalpha():
        if last.endswith("y") and last[-2] not in "aeiou":
            last_pattern = f"{re.escape(last[:-1])}(?:y|ies)"
        elif last.endswith(("s", "x", "z", "ch", "sh")):
            last_pattern = f"{re.escape(last)}(?:es)?"
        else:
            last_pattern = f"{re.escape(last)}s?"
        body = (
            f"{re.escape(prefix)}{re.escape(sep)}{last_pattern}"
            if sep
            else last_pattern
        )
    else:
        body = re.escape(spelling)
    return re.compile(r"(?<!\w)" + body + r"(?!\w)")


def mention_counter(document: CanonicalDocument) -> Callable[[Iterable[str]], int]:
    """Counts spelling occurrences on word boundaries without double-counting overlaps."""
    texts = tuple(
        glossary_key(block.text)
        for section in document.ordered_sections
        for block in textual_blocks(section)
    )

    def count(spellings: Iterable[str]) -> int:
        normalized = {glossary_key(spelling) for spelling in spellings}
        patterns = tuple(
            _spelling_pattern(spelling)
            for spelling in normalized if spelling
        )
        total = 0
        for text in texts:
            spans = sorted(
                (match.start(), match.end())
                for pattern in patterns for match in pattern.finditer(text)
            )
            end = -1
            for start, stop in spans:
                if start >= end:
                    total += 1
                    end = stop
        return total

    return count
