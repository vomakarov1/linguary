"""Unit tests for semantic XHTML rendering of pronunciation-sources.xhtml."""

from __future__ import annotations

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.book_pages import pronunciation_sources_document
from linguary.adapters.epub.pronunciation_notices import (
    IPA_KEY_LINK_LABEL,
    load_pronunciation_source_notices,
)

_XHTML_NS = "http://www.w3.org/1999/xhtml"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_TITLE = "Источники транскрипций и лицензии"


def _elements(root: etree._Element, local_name: str) -> list[etree._Element]:
    return list(root.findall(f".//{{{_XHTML_NS}}}{local_name}"))


def _text(node: etree._Element) -> str:
    return "".join(node.itertext())


def test_pronunciation_sources_document_full_verified_notices_structure() -> None:
    """Verified NOTICE.md + LICENSES.txt render as semantic XHTML with 0 <pre> tags."""
    notices_text = load_pronunciation_source_notices()
    root = pronunciation_sources_document(
        notices_text,
        title=_TITLE,
        language="ru",
        stylesheet="../styles.css",
        provenance_href="pronunciation-sources.json",
        ipa_key_href="ipa-key.xhtml#ipa-key",
    )

    # Valid serializable XML with explicit lang and xml:lang on <html>.
    serialized = etree.tostring(root, xml_declaration=True, encoding="utf-8")
    parsed = etree.fromstring(serialized)
    assert parsed.tag == f"{{{_XHTML_NS}}}html"
    assert parsed.get("lang") == "ru"
    assert parsed.get(_XML_LANG) == "ru"

    sections = _elements(parsed, "section")
    assert len(sections) == 1
    section = sections[0]
    assert section.get("id") == "pronunciation-sources"
    assert section.get("class") == "lg-sec lg-newpage linguary-pronunciation-sources"
    assert section.get("lang") == "ru"
    assert section.get(_XML_LANG) == "ru"

    # Zero <pre> tags anywhere in the document.
    assert _elements(parsed, "pre") == []

    # Headings from title + NOTICE.md (# -> h2, ## -> h3).
    assert [_text(h) for h in _elements(parsed, "h1")] == [_TITLE]
    assert "Данные произношения Wiktionary (Kaikki) и ipa-dict" in [
        _text(h) for h in _elements(parsed, "h2")
    ]
    assert "Происхождение и ограничения" in [_text(h) for h in _elements(parsed, "h3")]

    # Lists (including folded multi-line continuation items).
    lists = _elements(parsed, "ul")
    assert len(lists) == 3
    list_items = [_text(li) for li in _elements(parsed, "li")]
    assert any(
        "en_UK.tsv.gz — CC-BY-SA-4.0" in item and "English Wiktionary" in item and "Britfone" in item
        for item in list_items
    )
    assert any(
        "en_US.txt.gz — MIT" in item and "Lingliang Zhang" in item and "Kyle Gorman" in item
        for item in list_items
    )

    # Inline backtick code spans and provenance JSON in <code> (never in <a href>).
    code_texts = [_text(node) for node in _elements(parsed, "code")]
    assert "pronunciation-sources.json" in code_texts
    assert "en_UK.tsv.gz" in code_texts
    assert "en_US.txt.gz" in code_texts
    assert "LICENSES.txt" not in code_texts
    assert "CMUdict-IPA" in code_texts

    links = _elements(parsed, "a")
    assert len(links) == 1
    assert links[0].text == IPA_KEY_LINK_LABEL
    assert links[0].get("href") == "ipa-key.xhtml#ipa-key"
    assert all("pronunciation-sources.json" not in (a.get("href") or "") for a in links)

    # Markdown [label](url) and bare URLs are wrapped in <span class="lg-url">.
    url_spans = [
        _text(node)
        for node in _elements(parsed, "span")
        if node.get("class") == "lg-url"
    ]
    assert any(
        url == "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz"
        for url in url_spans
    )
    assert any(url.endswith("/data/en_US.txt") for url in url_spans)
    assert any(url == "https://creativecommons.org/licenses/by-sa/4.0/" for url in url_spans)

    # English licenses wrapped in <div class="lg-license" lang="en" xml:lang="en">.
    license_divs = [
        node for node in _elements(parsed, "div") if node.get("class") == "lg-license"
    ]
    assert len(license_divs) == 6
    for div in license_divs:
        assert div.get("lang") == "en"
        assert div.get(_XML_LANG) == "en"
        assert _elements(div, "p")
        assert "Источник:" not in _text(div)

    licenses_text = "\n".join(_text(div) for div in license_divs)
    assert "Creative Commons Attribution-ShareAlike 4.0 International" in licenses_text
    assert "The MIT License (MIT)" in licenses_text
    assert "Copyright (c) Jose Llarena" in licenses_text
    assert "Copyright (c) 2016 dohliam" in licenses_text
    assert "Copyright (c) 2016 Lingliang Zhang" in licenses_text
    assert "Copyright (c) 2012-2013 Kyle Gorman <gormanky@ohsu.edu>" in licenses_text
    assert "# Copyright" not in licenses_text
    assert "Copyright (C) 1993-2015 Carnegie Mellon University" in licenses_text
    assert "``AS IS''" in licenses_text
    assert "GNU GENERAL PUBLIC LICENSE" not in licenses_text

    full_text = _text(parsed)
    assert "LICENSES.txt" not in full_text
    assert "GPL" not in full_text
    assert "GNU GENERAL PUBLIC LICENSE" not in full_text
    assert "Для проверки" in full_text
    for phrase in (
        "CC-BY-SA-4.0",
        "MIT",
        "Wiktionary",
        "Kaikki",
        "Britfone",
        "Copyright (c) 2016 dohliam",
        "Kyle Gorman",
    ):
        assert phrase in full_text


def test_pronunciation_sources_document_optional_ipa_key_link() -> None:
    """IPA key link is omitted for None, blank, or external URLs."""
    for href in (None, "", "   ", "https://example.com/ipa-key.xhtml"):
        root = pronunciation_sources_document(
            "Краткое уведомление.",
            title=_TITLE,
            language="ru",
            stylesheet="../styles.css",
            provenance_href="pronunciation-sources.json",
            ipa_key_href=href,
        )
        assert _elements(root, "a") == []
        assert IPA_KEY_LINK_LABEL not in _text(root)


def test_pronunciation_sources_parser_edge_cases() -> None:
    """Cover headings, empty input, inline syntax, URL punctuation, and license transitions."""
    empty_root = pronunciation_sources_document(
        "   \n\n  ",
        title=_TITLE,
        language="ru",
        stylesheet="../styles.css",
        provenance_href="pronunciation-sources.json",
    )
    assert _elements(empty_root, "pre") == []
    assert _elements(empty_root, "div") == []
    assert [_text(h) for h in _elements(empty_root, "h1")] == [_TITLE]

    sample = "\n".join(
        [
            "# Раздел с `кодом`",
            "## Подраздел",
            "### Глубокий заголовок",
            "Короткий абзац со ссылкой [пример](https://example.com/ref) и адресом https://example.com/page.",
            "- Пункт один",
            "  продолжение пункта.",
            "- Пункт два",
            "## После списка без пустой строки",
            "1234567890 1234567890 1234567890 1234567890 1234567890",
            "",
            "Short note.",
            "",
            "This standalone English paragraph is definitely longer than forty characters and has no Cyrillic.",
            "",
            "Short English continuation.",
            "",
            "Русский абзац закрывает лицензию.",
            "- Сразу список после абзаца",
            "",
            "# Copyright (c) 2024 Author",
            "#",
            "# Free to use under MIT.",
            "#",
            "# See <http://example.org/license/>.",
            "#",
            "",
            "# Pronunciation Notice",
            "Короткое описание.",
            "",
            "# Permission is hereby granted",
            "# without warranty.",
            "",
            "Конец документа.",
        ]
    )
    root = pronunciation_sources_document(
        sample,
        title=_TITLE,
        language="ru",
        stylesheet="../styles.css",
        provenance_href="pronunciation-sources.json",
    )

    assert _elements(root, "pre") == []
    assert [_text(h) for h in _elements(root, "h2")] == [
        "Раздел с кодом",
        "Pronunciation Notice",
    ]
    assert [_text(h) for h in _elements(root, "h3")] == [
        "Подраздел",
        "После списка без пустой строки",
    ]
    assert [_text(h) for h in _elements(root, "h4")] == ["Глубокий заголовок"]
    assert "кодом" in [_text(c) for c in _elements(root, "code")]

    # Bare URL strips trailing sentence period into tail text.
    url_spans = [
        node for node in _elements(root, "span") if node.get("class") == "lg-url"
    ]
    assert [_text(span) for span in url_spans] == [
        "https://example.com/ref",
        "https://example.com/page",
        "http://example.org/license/",
    ]
    assert url_spans[1].tail == "."
    assert url_spans[2].tail == ">."

    # List immediately followed by heading and paragraph immediately followed by list.
    lists = _elements(root, "ul")
    assert len(lists) == 2
    assert [_text(li) for li in _elements(lists[0], "li")] == [
        "Пункт один продолжение пункта.",
        "Пункт два",
    ]
    assert [_text(li) for li in _elements(lists[1], "li")] == [
        "Сразу список после абзаца",
    ]

    # Three distinct English license divs: heuristic Latin block, # Copyright block, and #-commented block without trailing '#'.
    license_divs = [
        node for node in _elements(root, "div") if node.get("class") == "lg-license"
    ]
    assert len(license_divs) == 3
    assert [_text(p) for p in _elements(license_divs[0], "p")] == [
        "This standalone English paragraph is definitely longer than forty characters and has no Cyrillic.",
        "Short English continuation.",
    ]
    assert [_text(p) for p in _elements(license_divs[1], "p")] == [
        "Copyright (c) 2024 Author",
        "Free to use under MIT.",
        "See <http://example.org/license/>.",
    ]
    assert [_text(p) for p in _elements(license_divs[2], "p")] == [
        "Permission is hereby granted without warranty.",
    ]


def test_ipa_key_document_toggles_standalone_ipa_note() -> None:
    """`ipa_key_document` emits `_IPA_STANDALONE_NOTE` only when `has_standalone_ipa=True`."""
    from linguary.adapters.epub.book_pages import ipa_key_document
    from linguary.application.layout.ipa_reference import IpaSymbol

    symbols = (IpaSymbol("ɪ", "sit /sɪt/", "краткий звук"),)

    with_standalone = ipa_key_document(
        symbols,
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
        has_standalone_ipa=True,
    )
    with_text = _text(with_standalone)
    assert "Слова только с произношением (без перевода)" in with_text
    assert "Произношение:" not in with_text
    assert "a, b, c" not in with_text

    without_standalone = ipa_key_document(
        symbols,
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
        has_standalone_ipa=False,
    )
    without_text = _text(without_standalone)
    assert "Здесь только знаки, которые встречаются в этой книге." in without_text
    assert "Слова только с произношением" not in without_text
    assert "Произношение:" not in without_text


def test_ipa_key_document_groups_symbols_cleans_uk_display_and_handles_missing_group() -> None:
    """`ipa_key_document` groups symbols into 5 categories, shows UK non-rhotic note without US noise, and preserves 3-arg `IpaSymbol`."""
    from linguary.adapters.epub.book_pages import ipa_key_document
    from linguary.application.layout.ipa_reference import IPA_GROUP_LABELS, IPA_REFERENCE, IpaSymbol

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
        has_standalone_ipa=True,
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
    assert "в US" not in uk_text
    assert "(UK)" not in uk_text

    # 3-argument IpaSymbol without `group`: known symbol uses `_GROUP_BY_SYMBOL`, unknown falls back to «Прочие знаки».
    legacy_doc = ipa_key_document(
        (
            IpaSymbol("ʊ", "foot /fʊt/", "краткое «у»"),
            IpaSymbol("ʔ", "uh-oh /ˈʌʔəʊ/", "гортанная смычка"),
        ),
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
        has_standalone_ipa=False,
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


def test_legend_document_english_help_example_has_no_translation_and_clean_ipa() -> None:
    """`legend_document` renders an original-only English-help mini-example without `<p class="lg-tr">` or inline IPA letters."""
    from linguary.adapters.epub.book_pages import legend_document
    from linguary.adapters.epub.writer import _XML_LANG

    doc = legend_document(
        ("Абзац оригинала всегда идёт первым.",),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=True,
        has_translation=False,
        has_standalone_ipa=True,
    )
    assert [p for p in _elements(doc, "p") if p.get("class") == "lg-tr"] == []
    src = next(p for p in _elements(doc, "p") if p.get("class") == "lg-src")
    assert src.get("lang") == "en"
    assert src.get(_XML_LANG) == "en"
    ipa_refs = [
        span
        for span in _elements(src, "span")
        if "lg-example-ref-ipa" in set((span.get("class") or "").split())
    ]
    assert ipa_refs == []

    ol = _elements(doc, "ol")[0]
    assert ol.get("lang") == "ru"
    assert ol.get(_XML_LANG) == "ru"
    en_paragraphs = [
        p for p in _elements(ol, "p") if p.get("lang") == "en" and p.get(_XML_LANG) == "en"
    ]
    assert [_text(p) for p in en_paragraphs] == [
        "weak, soft, hard to see",
        "She could not stop herself from laughing.",
    ]
    ipa_group = next(
        li for li in _elements(ol, "li") if "lg-ipa-group" in (li.get("class") or "").split()
    )
    assert _text(ipa_group) == "mysterious /mɪˈstɪərɪəs/"


def test_pronunciation_notice_bundle_rejects_legacy_gpl_snapshot_fail_closed() -> None:
    """Legacy SQLite evidence referencing the removed GPL-3.0 UK snapshot fails closed on export."""
    import pytest
    from linguary.adapters.epub.pronunciation_notices import pronunciation_notice_bundle
    from linguary.application.ports.epub import EpubWriteRequest
    from linguary.domain import (
        BlockProcessingResult,
        BlockTreatment,
        BlockType,
        BookMetadata,
        CanonicalDocument,
        DocumentBlock,
        DocumentSection,
        SourceReference,
    )
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    legacy_sha = "972cd67dd5f96bc5660e28070cde26e3928abcd7"
    block = DocumentBlock.create(
        document_id="book-legacy",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text="The colonel waited.",
        source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
    )
    doc = CanonicalDocument(
        id="book-legacy",
        metadata=BookMetadata(title="Legacy"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-1",
                document_id="book-legacy",
                title="Chapter 1",
                order=0,
                source_resource_path="ch1.xhtml",
                blocks=(block,),
            ),
        ),
    )
    legacy_evidence = PronunciationEvidence(
        source_id="ipa-dict",
        source_version=f"ipa-dict@{legacy_sha}:parser-1",
        entry_id="en_UK.txt:1:colonel",
        sense_id=None,
        part_of_speech=None,
        dictionary_form="colonel",
        dictionary_ipa="kˈɜːnəl",
        attribution="IPA-Dict",
        kind="lexicon_form",
        license_id="GPL-3.0",
        source_uri=f"https://raw.githubusercontent.com/open-dict-data/ipa-dict/{legacy_sha}/data/en_UK.txt",
    )
    start = block.text.index("colonel")
    results = {
        block.id: BlockProcessingResult(
            block_id=block.id,
            treatment=BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                PronunciationAssistance(
                    SourceAnchor(block.id, start, start + len("colonel"), "colonel"),
                    "colonel",
                    "kˈɜːnəl",
                    "uk",
                    "ph-colonel",
                    legacy_evidence,
                ),
            ),
        )
    }
    request = EpubWriteRequest(document=doc, target_path="/tmp/unused.epub", block_results=results)
    with pytest.raises(ValueError, match="pronunciation source notices are unavailable"):
        pronunciation_notice_bundle(request)


def test_pronunciation_notice_bundle_supports_lexicon_only_glossary_only_and_combined() -> None:
    """MR 5b: all 3 provenance combinations render clean XHTML (0 <pre>, no GPL) and valid JSON."""
    import json
    from linguary.adapters.epub.pronunciation_notices import pronunciation_notice_bundle
    from linguary.adapters.pronunciation.source import (
        UK_SOURCE_ID,
        UK_SOURCE_URI,
        UK_SOURCE_VERSION,
    )
    from linguary.application.ports.epub import EpubWriteRequest
    from linguary.domain import (
        BlockProcessingResult,
        BlockTreatment,
        BlockType,
        BookMetadata,
        CanonicalDocument,
        DocumentBlock,
        DocumentSection,
        SourceReference,
    )
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
        PronunciationAssistance,
        PronunciationEvidence,
    )

    block = DocumentBlock.create(
        document_id="book-comb",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text="The colonel greeted McGonagall.",
        source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
    )
    doc = CanonicalDocument(
        id="book-comb",
        metadata=BookMetadata(title="Combined"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-1",
                document_id="book-comb",
                title="Chapter 1",
                order=0,
                source_resource_path="ch1.xhtml",
                blocks=(block,),
            ),
        ),
    )
    lex_start = block.text.index("colonel")
    lex_item = PronunciationAssistance(
        SourceAnchor(block.id, lex_start, lex_start + len("colonel"), "colonel"),
        "colonel",
        "ˈkɜːnəl",
        "uk",
        "ph-colonel",
        PronunciationEvidence(
            source_id=UK_SOURCE_ID,
            source_version=UK_SOURCE_VERSION,
            entry_id="uk:1:colonel",
            sense_id=None,
            part_of_speech=None,
            dictionary_form="colonel",
            dictionary_ipa="ˈkɜːnəl",
            attribution="Wiktionary / Kaikki",
            kind="lexicon_form",
            license_id="CC-BY-SA-4.0",
            source_uri=UK_SOURCE_URI,
        ),
    )
    gl_start = block.text.index("McGonagall")
    gl_item = PronunciationAssistance(
        SourceAnchor(block.id, gl_start, gl_start + len("McGonagall"), "McGonagall"),
        "McGonagall",
        "məˈɡɒnəɡəl",
        "uk",
        "ph-mcg",
        PronunciationEvidence(
            source_id=GLOSSARY_PRONUNCIATION_SOURCE_ID,
            source_version=GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            entry_id="glossary:McGonagall:uk",
            sense_id=None,
            part_of_speech=None,
            dictionary_form="McGonagall",
            dictionary_ipa="məˈɡɒnəɡəl",
            attribution=GLOSSARY_PRONUNCIATION_ATTRIBUTION,
            kind="glossary_approved",
        ),
    )

    def _run_case(items: tuple[PronunciationAssistance, ...]):
        results = {
            block.id: BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.READ_AS_IS,
                pronunciation_assistances=items,
            )
        }
        bundle = pronunciation_notice_bundle(
            EpubWriteRequest(document=doc, target_path="/tmp/unused.epub", block_results=results)
        )
        assert bundle is not None
        xhtml = pronunciation_sources_document(
            bundle.text,
            title=_TITLE,
            language="ru",
            stylesheet="../styles.css",
            provenance_href="pronunciation-sources.json",
            ipa_key_href="ipa-key.xhtml#ipa-key",
        )
        assert _elements(xhtml, "pre") == []
        text = _text(xhtml)
        assert "GPL" not in text
        return json.loads(bundle.provenance_json()), text, xhtml

    # 1. Lexicon only
    lex_json, lex_text, _ = _run_case((lex_item,))
    assert [s["source_id"] for s in lex_json["sources"]] == [UK_SOURCE_ID]
    assert "Wiktionary" in lex_text
    assert "book-glossary" not in lex_text

    # 2. Glossary only
    gl_json, gl_text, gl_xhtml = _run_case((gl_item,))
    assert gl_json["sources"] == [
        {
            "source_id": "book-glossary",
            "source_version": "book-glossary:v1",
            "license_id": None,
            "source_uri": None,
        }
    ]
    assert gl_json["entries"] == [
        {
            "form": "McGonagall",
            "ipa": "məˈɡɒnəɡəl",
            "display_ipa": "/məˈɡɒnəɡəl/",
            "variant": "uk",
            "entry_id": "glossary:McGonagall:uk",
            "source_idx": 0,
        }
    ]
    assert "Утверждённый глоссарий книги" in gl_text
    assert "book-glossary" in gl_text
    assert "CC-BY-SA-4.0" not in gl_text
    assert [node for node in _elements(gl_xhtml, "div") if node.get("class") == "lg-license"] == []

    # 3. Both dictionary and book-glossary
    both_json, both_text, _ = _run_case((lex_item, gl_item))
    assert {s["source_id"] for s in both_json["sources"]} == {UK_SOURCE_ID, "book-glossary"}
    source_by_form = {
        e["form"]: both_json["sources"][e["source_idx"]]["source_id"]
        for e in both_json["entries"]
    }
    assert source_by_form == {"colonel": UK_SOURCE_ID, "McGonagall": "book-glossary"}
    assert "Утверждённый глоссарий книги" in both_text
    assert "Wiktionary" in both_text
    assert "CC-BY-SA-4.0" in both_text


