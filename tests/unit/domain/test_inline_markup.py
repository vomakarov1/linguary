"""Unit tests for pure domain inline italic markup (`linguary.domain.inline_markup`)."""

from __future__ import annotations

import pytest

from linguary.domain.inline_markup import (
    parse_inline_italic_runs,
    strip_inline_italics,
    validate_inline_italics,
)


class TestValidateInlineItalics:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "Обычный русский текст без тегов.",
            "<i>Никогда</i> не говори так.",
            "<i>А</i> и <i>Б</i> сидели на трубе.",
            "<i>Подожди меня!</i>",
            "<i>Первая строка</i>\n<i>Вторая строка</i>",
            "x < y и y > z",
            "2 < 3",
            "a < b and c > d",
            "2<3 и 4>1",
            "x < i и i > z",
            "<i>Формула: x < y и y > z</i> — верно.",
        ],
    )
    def test_accepts_valid_italics_and_math_comparisons(self, text: str) -> None:
        assert validate_inline_italics(text) is None

    @pytest.mark.parametrize(
        "text",
        [
            "<i>текст",
            "текст</i>",
            "</i>текст<i>",
            "<i>а <i>б</i></i>",
            "<i></i>",
            "<i>  </i>",
            "<i>\t\u00a0</i>",
            "<i>а\nб</i>",
            "<i>а\r\nб</i>",
            '<i class="x">а</i>',
            '<i onclick="alert(1)">а</i>',
            "<i >а</i>",
            "<i>а</i >",
            "<i>а</ i>",
            "<I>а</I>",
            "<b>а</b>",
            "<em>а</em>",
            "<script>x</script>",
            '<a href="https://example.com">y</a>',
            "<!-- comment -->",
            "<br/>",
            "<?xml version='1.0'?>",
            "текст <i",
            "текст </i",
            '<i>ок</i> <i class="x"',
            "<i><i</i>",
        ],
    )
    def test_rejects_invalid_or_foreign_markup(self, text: str) -> None:
        error = validate_inline_italics(text)
        assert error is not None
        assert isinstance(error, str)
        assert error.strip()


class TestStripInlineItalics:
    def test_removes_literal_italic_tags_only(self) -> None:
        assert strip_inline_italics("<i>Никогда</i> не говори <i>так</i>.") == (
            "Никогда не говори так."
        )
        assert strip_inline_italics("<i>незакрытый") == "незакрытый"
        assert strip_inline_italics("лишний</i>") == "лишний"
        assert strip_inline_italics("x < y и y > z") == "x < y и y > z"
        assert strip_inline_italics("<b>жирный</b>") == "<b>жирный</b>"


class TestParseInlineItalicRuns:
    def test_empty_string_returns_empty_tuple(self) -> None:
        assert parse_inline_italic_runs("") == ()

    def test_plain_text_and_math_comparisons(self) -> None:
        assert parse_inline_italic_runs("Обычный текст") == (("Обычный текст", False),)
        assert parse_inline_italic_runs("x < y и y > z") == (("x < y и y > z", False),)

    def test_splits_valid_italic_runs(self) -> None:
        assert parse_inline_italic_runs("<i>Никогда</i> не говори так") == (
            ("Никогда", True),
            (" не говори так", False),
        )
        assert parse_inline_italic_runs("<i>А</i> и <i>Б</i>") == (
            ("А", True),
            (" и ", False),
            ("Б", True),
        )
        assert parse_inline_italic_runs("<i>целая строка</i>") == (
            ("целая строка", True),
        )

    @pytest.mark.parametrize(
        ("broken", "expected"),
        [
            ("<i>незакрытый текст", (("незакрытый текст", False),)),
            ("текст</i>", (("текст", False),)),
            ("<i>а <i>б</i></i>", (("а б", False),)),
            ("<i>а\nб</i>", (("а\nб", False),)),
            ("<script>alert(1)</script>", (("<script>alert(1)</script>", False),)),
            ("<i></i>", ()),
        ],
    )
    def test_fail_closed_on_invalid_input(
        self, broken: str, expected: tuple[tuple[str, bool], ...]
    ) -> None:
        assert parse_inline_italic_runs(broken) == expected
