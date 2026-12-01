"""Tests that `ipa_key()` includes the length mark `ː` when long vowels occur."""

from __future__ import annotations

import pytest

from linguary.application.layout.ipa_reference import ipa_key


def test_ipa_key_includes_length_mark_for_long_vowels() -> None:
    symbols = tuple(item.symbol for item in ipa_key(["/kɑː/", "/bɜːd/"]))
    assert "ɑː" in symbols
    assert "ɜː" in symbols
    assert "ː" in symbols


@pytest.mark.parametrize("ipa", ["/siː/", "/fuːd/", "/kɑː/", "/lɔː/", "/bɜːd/"])
def test_ipa_key_includes_length_mark_for_each_long_vowel(ipa: str) -> None:
    symbols = tuple(item.symbol for item in ipa_key([ipa]))
    assert "ː" in symbols


def test_ipa_key_omits_length_mark_without_long_vowels() -> None:
    symbols = tuple(item.symbol for item in ipa_key(["/kæt/", "/sɪt/"]))
    assert "ː" not in symbols
