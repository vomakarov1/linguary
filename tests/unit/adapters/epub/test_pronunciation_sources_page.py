"""Unit tests for pronunciation notices loader, IPA key document, and legend example."""

from __future__ import annotations

from lxml import etree  # ty: ignore[missing-module-member]
import pytest

from linguary.adapters.epub import pronunciation_notices
from linguary.adapters.epub.book_pages import ipa_key_document, legend_document
from linguary.adapters.epub.pronunciation_notices import load_pronunciation_source_notices
from linguary.adapters.epub.writer import _XML_LANG
from linguary.application.layout.ipa_reference import IPA_GROUP_LABELS, IPA_REFERENCE, IpaSymbol

_XHTML_NS = "http://www.w3.org/1999/xhtml"


def _elements(root: etree._Element, local_name: str) -> list[etree._Element]:
    return list(root.findall(f".//{{{_XHTML_NS}}}{local_name}"))


def _text(node: etree._Element) -> str:
    return "".join(node.itertext())


def test_load_pronunciation_source_notices_verifies_hashes_and_omits_gpl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundled web notices verify SHA-256 hashes and ship CC-BY-SA-4.0 + MIT without GPL."""
    notices_text = load_pronunciation_source_notices()
    assert "Wiktionary" in notices_text
    assert "Kaikki" in notices_text
    assert "CC-BY-SA-4.0" in notices_text
    assert "MIT" in notices_text
    assert "GPL" not in notices_text
    assert "GNU GENERAL PUBLIC LICENSE" not in notices_text

    monkeypatch.setitem(pronunciation_notices._NOTICE_HASHES, "NOTICE.md", "0" * 64)
    with pytest.raises(ValueError, match="invalid pronunciation source notices"):
        load_pronunciation_source_notices()


def test_ipa_key_document_omits_standalone_note_and_sources_link() -> None:
    """`ipa_key_document` does not duplicate the standalone IPA note from legend or link to sources."""
    symbols = (IpaSymbol("ɪ", "sit /sɪt/", "краткий звук"),)

    doc = ipa_key_document(
        symbols,
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
    )
    text = _text(doc)
    assert "Здесь только знаки, которые встречаются в этой книге." in text
    assert "Слова только с произношением" not in text
    assert "Источники транскрипций и лицензии" not in text
    assert "Произношение:" not in text
    assert _elements(doc, "a") == []


def test_ipa_key_document_groups_symbols_cleans_uk_display_and_handles_missing_group() -> None:
    """`ipa_key_document` groups symbols into 5 categories, shows UK non-rhotic note without US noise, and preserves 3-arg `IpaSymbol`."""
    uk_symbols = tuple(
        item
        for item in IPA_REFERENCE
        if item.symbol in {"ɪ", "i", "ɒ", "iː", "əʊ", "tʃ", "ˈ"}
    )
    uk_doc = ipa_key_document(
        uk_symbols,
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
        ipa_variants=frozenset({"uk"}),
    )
    group_rows = [
        row for row in _elements(uk_doc, "tr") if row.get("class") == "lg-key-group"
    ]
    assert [_text(row) for row in group_rows] == [label for _, label in IPA_GROUP_LABELS]
    for row in group_rows:
        headers = _elements(row, "th")
        assert len(headers) == 1 and headers[0].get("colspan") == "3"

    uk_text = _text(uk_doc)
    assert "буква r на конце слова и перед согласными обычно не произносится" in uk_text
    assert "Слова только с произношением" not in uk_text
    assert "Источники транскрипций" not in uk_text
    assert "в US" not in uk_text
    assert "(UK)" not in uk_text
    assert _elements(uk_doc, "a") == []

    # 3-argument IpaSymbol without `group`: known symbol uses `_GROUP_BY_SYMBOL`, unknown falls back to «Прочие знаки».
    legacy_doc = ipa_key_document(
        (
            IpaSymbol("ʊ", "foot /fʊt/", "краткое «у»"),
            IpaSymbol("ʔ", "uh-oh /ˈʌʔəʊ/", "гортанная смычка"),
        ),
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
    )
    legacy_groups = [
        _text(row)
        for row in _elements(legacy_doc, "tr")
        if row.get("class") == "lg-key-group"
    ]
    assert legacy_groups == ["Краткие гласные", "Прочие знаки"]
    data_rows = [row for row in _elements(legacy_doc, "tr") if _elements(row, "td")]
    assert len(data_rows) == 2
    assert [_text(_elements(row, "td")[0]) for row in data_rows] == ["ʊ", "ʔ"]


def test_legend_document_english_help_example_has_no_translation_and_separate_speaker_unit() -> None:
    """`legend_document` renders plain-text key notice, original-only English-help example, and separate speaker dialogue unit."""
    doc = legend_document(
        (
            "Абзац оригинала всегда идёт первым.",
            "Ключ к знакам — на следующей странице.",
        ),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=True,
        has_translation=False,
        has_standalone_ipa=True,
        has_speakers=True,
    )
    assert _elements(doc, "a") == []
    assert "Ключ к знакам — на следующей странице." in _text(doc)
    assert [p for p in _elements(doc, "p") if p.get("class") == "lg-tr"] == []

    units = [
        div
        for div in _elements(doc, "div")
        if "lg-unit" in set((div.get("class") or "").split())
    ]
    assert len(units) == 2
    narrative_unit, speaker_unit = units

    src = next(p for p in _elements(narrative_unit, "p") if p.get("class") == "lg-src")
    assert src.get("lang") == "en"
    assert src.get(_XML_LANG) == "en"
    ipa_refs = [
        span
        for span in _elements(src, "span")
        if "lg-example-ref-ipa" in set((span.get("class") or "").split())
    ]
    assert ipa_refs == []

    ol = _elements(narrative_unit, "ol")[0]
    assert ol.get("lang") == "ru"
    assert ol.get(_XML_LANG) == "ru"
    assert _elements(ol, "p") == []
    en_spans = [
        span
        for span in _elements(ol, "span")
        if "lg-note-body" in (span.get("class") or "").split()
        and span.get("lang") == "en"
        and span.get(_XML_LANG) == "en"
    ]
    assert [_text(span) for span in en_spans] == [
        "weak, soft, hard to see",
        "She could not stop herself from laughing.",
    ]
    aux_ul = _elements(narrative_unit, "ul")[0]
    assert "lg-notes-aux" in (aux_ul.get("class") or "").split()
    assert aux_ul.get("lang") == "ru"
    assert aux_ul.get(_XML_LANG) == "ru"
    assert ol.getnext() is aux_ul
    ipa_group = next(
        li for li in _elements(aux_ul, "li") if "lg-ipa-group" in (li.get("class") or "").split()
    )
    assert _text(ipa_group) == "mysterious /mɪˈstɪərɪəs/"
    assert "Говорит Анна" not in _text(narrative_unit)

    # Speaker example lives in its own untranslated dialogue mini-unit with ul.lg-notes-aux (no ol.lg-notes).
    assert speaker_unit.get("class") == "lg-unit lg-end"
    assert [p for p in _elements(speaker_unit, "p") if p.get("class") == "lg-tr"] == []
    assert _elements(speaker_unit, "ol") == []
    speaker_src = next(p for p in _elements(speaker_unit, "p") if p.get("class") == "lg-src")
    assert speaker_src.get("lang") == "en"
    assert speaker_src.get(_XML_LANG) == "en"
    assert speaker_src.text == "‘Are you ready?’"
    speaker_ul = _elements(speaker_unit, "ul")[0]
    assert "lg-notes-aux" in (speaker_ul.get("class") or "").split()
    assert speaker_ul.get("lang") == "ru"
    assert speaker_ul.get(_XML_LANG) == "ru"
    speaker_lis = _elements(speaker_ul, "li")
    assert len(speaker_lis) == 1
    assert speaker_lis[0].get("class") == "lg-note-plain"
    assert _elements(speaker_lis[0], "p") == []
    assert [
        _text(span)
        for span in _elements(speaker_lis[0], "span")
        if "lg-note-body" in (span.get("class") or "").split()
    ] == ["Говорит Анна"]
