"""Tests for Run 1 audit hardening WS-6 (EPUB adapter & apostrophe typography)."""

from __future__ import annotations

from pathlib import Path
import zipfile

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.book_pages import (
    append_review,
    append_who,
    ipa_key_document,
    legend_document,
    pronunciation_sources_document,
    who_is_who_document,
)
from linguary.adapters.epub.layout_render import render_unit, render_verse_stanza
from linguary.adapters.epub.pronunciation_notices import (
    format_epub_pronunciation_notices,
    load_pronunciation_source_notices,
)
from linguary.adapters.epub.writer import (
    _STYLESHEET,
    EpubExportWriter,
    _SectionState,
    _ipa_key_link,
    _normalize_previously_apostrophes,
    verify_exported_epub,
)
from linguary.application.layout.book import BookLayout, ChapterLayout
from linguary.application.layout.ipa_reference import IpaSymbol
from linguary.application.layout.legend import LayoutFeatures
from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.review import ReviewEntry
from linguary.application.layout.units import (
    LayoutUnit,
    NumberedNote,
    _normalize_english_apostrophes,
)
from linguary.application.layout.who_is_who import WhoEntry
from linguary.application.ports.epub import EpubWriteRequest
from linguary.domain import (
    BlockType,
    BookMetadata,
    CanonicalDocument,
    ConceptType,
    DocumentBlock,
    DocumentSection,
    SourceReference,
)

_XHTML = "http://www.w3.org/1999/xhtml"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def _assert_all_lang_have_xml_lang(root: etree._Element) -> None:
    found = 0
    for el in root.iter():
        if "lang" in el.attrib:
            found += 1
            assert el.attrib.get(_XML_LANG) == el.attrib["lang"], (
                f"Element <{el.tag}> has lang={el.attrib['lang']!r} "
                f"without matching xml:lang={el.attrib.get(_XML_LANG)!r}"
            )
    assert found > 0


def _elements(root: etree._Element, tag: str) -> list[etree._Element]:
    return [el for el in root.iter() if el.tag == f"{{{_XHTML}}}{tag}"]


def _classes(node: etree._Element) -> set[str]:
    return set((node.get("class") or "").split())


def _block(
    text: str,
    *,
    block_id: str = "b-1",
    block_type: BlockType = BlockType.PARAGRAPH,
    order: int = 0,
    resource_path: str = "chapter.xhtml",
) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id="sec-1",
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference(
            resource_path=resource_path,
            structural_path=f"/body/*[{order + 1}]",
        ),
    )


def test_format_epub_pronunciation_notices_handles_real_wrapped_notice_md() -> None:
    raw = load_pronunciation_source_notices()
    formatted = format_epub_pronunciation_notices(raw)
    assert "LICENSES.txt" not in formatted
    assert "поставляются в том же каталоге" not in formatted
    assert "не исправлены и не дополнены" not in formatted
    assert "display_ipa" in formatted
    assert "Для проверки" in formatted
    assert format_epub_pronunciation_notices(formatted) == formatted


def test_previously_apostrophes_handles_phrases_without_breaking_dialect_or_single_word() -> None:
    assert (
        _normalize_previously_apostrophes("About 'the boy who lived' again.")
        == "About ‘the boy who lived’ again."
    )
    assert _normalize_previously_apostrophes("He said 'hello'.") == "He said 'hello'."
    assert (
        _normalize_previously_apostrophes("'Scuse me, an 'undred miles.")
        == "’Scuse me, an ’undred miles."
    )
    assert (
        _normalize_previously_apostrophes("'Scuse me, the Dursleys' house.")
        == "’Scuse me, the Dursleys’ house."
    )
    assert (
        _normalize_previously_apostrophes("About 'the boy's owl' again.")
        == "About ‘the boy’s owl’ again."
    )
    # Unified behavior in application/layout/units.py
    assert (
        _normalize_english_apostrophes("About 'the boy who lived' again.")
        == "About ‘the boy who lived’ again."
    )
    assert _normalize_english_apostrophes("He said 'hello'.") == "He said 'hello'."
    assert (
        _normalize_english_apostrophes("'Scuse me, an 'undred miles.")
        == "’Scuse me, an ’undred miles."
    )
    # MAJ-6 regressions: single-word quoted speech with punctuation and dialect elisions before possessive s'
    assert _normalize_english_apostrophes("'Hello,' he said.") == "'Hello,' he said."
    assert _normalize_english_apostrophes("'Wait!' she cried.") == "'Wait!' she cried."
    assert _normalize_english_apostrophes("'Wait…' he whispered.") == "'Wait…' he whispered."
    assert (
        _normalize_english_apostrophes("I saw 'im at the Dursleys' house.")
        == "I saw ’im at the Dursleys’ house."
    )
    assert (
        _normalize_english_apostrophes("'Cause he went to the Dursleys' house.")
        == "’Cause he went to the Dursleys’ house."
    )
    assert (
        _normalize_english_apostrophes("He took 'is coat from the Dursleys' house.")
        == "He took ’is coat from the Dursleys’ house."
    )
    assert (
        _normalize_english_apostrophes("Tell 'er I'm goin' home.")
        == "Tell ’er I’m goin’ home."
    )
    assert (
        _normalize_english_apostrophes("He said 'is that true' yesterday.")
        == "He said ‘is that true’ yesterday."
    )
    assert (
        _normalize_english_apostrophes("He said 'old friends' are best.")
        == "He said ‘old friends’ are best."
    )


def test_ipa_key_link_nested_chapter_and_none_and_legend_backref() -> None:
    assert (
        _ipa_key_link("Text/ch1.xhtml", "linguary/ipa-key.xhtml")
        == "../linguary/ipa-key.xhtml#ipa-key"
    )
    assert _ipa_key_link("ch1.xhtml", None) is None

    doc = legend_document(
        ("Строка легенды.",),
        language="ru",
        stylesheet="linguary.css",
        has_notes=True,
    )
    text = "".join(doc.itertext())
    assert "↩" in text
    _assert_all_lang_have_xml_lang(doc)

    # Without has_notes, backref sentence is omitted.
    doc_no_notes = legend_document(
        ("Строка легенды.",),
        language="ru",
        stylesheet="linguary.css",
        has_notes=False,
    )
    assert "↩" not in "".join(doc_no_notes.itertext())


def test_all_book_pages_carry_matching_xml_lang_on_every_lang_attribute() -> None:
    bilingual_legend = legend_document(
        ("Строка легенды.",),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=False,
        has_translation=True,
        has_notes=True,
        has_standalone_ipa=True,
        has_speakers=True,
    )
    _assert_all_lang_have_xml_lang(bilingual_legend)

    eh_legend = legend_document(
        ("Строка легенды.",),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=True,
        has_translation=False,
        has_notes=True,
        has_standalone_ipa=True,
        has_speakers=True,
    )
    _assert_all_lang_have_xml_lang(eh_legend)

    ipa_doc = ipa_key_document(
        (IpaSymbol("ɪ", "sit /sɪt/", "краткий «и»"),),
        language="ru",
        example_language="en",
        stylesheet="../linguary.css",
    )
    _assert_all_lang_have_xml_lang(ipa_doc)

    who_doc = who_is_who_document(
        (WhoEntry("Alice", "Алиса", ConceptType.PERSON, "Героиня.", None, 1),),
        language="ru",
        source_language="en",
        stylesheet="../linguary.css",
    )
    _assert_all_lang_have_xml_lang(who_doc)

    sources_doc = pronunciation_sources_document(
        load_pronunciation_source_notices(),
        title="Источники транскрипций и лицензии",
        language="ru",
        stylesheet="../linguary.css",
        provenance_href="pronunciation-sources.json",
        ipa_key_href="ipa-key.xhtml#ipa-key",
    )
    _assert_all_lang_have_xml_lang(sources_doc)

    chapter_front = etree.Element(f"{{{_XHTML}}}section")
    append_who(
        chapter_front,
        (WhoEntry("Alice", "Алиса", ConceptType.PERSON, "Героиня.", None, 1),),
        source_language="en",
    )
    append_review(
        chapter_front,
        (ReviewEntry("faint", "слабый", 1),),
        source_language="en",
    )
    _assert_all_lang_have_xml_lang(chapter_front)


def test_render_unit_and_verse_stanza_ipa_key_link_note_body_and_xml_lang() -> None:
    text = "He yawned beside the colonel and smiled."
    block = _block(text, resource_path="Text/ch1.xhtml")
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(block,),
    )
    notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=(),
                term="to yawn",
                ipa="/jɔːnd/",
                variant="uk",
                body=("зевать",),
                marker_end=text.index("yawned") + len("yawned"),
                origin="glossary_hint",
                difficulty_kinds=(),
                ipa_form="yawned",
            ),
            marker_label="1",
        ),
        NumberedNote(
            2,
            LayoutNote(
                labels=(),
                term=None,
                ipa="/smaɪld/",
                variant="uk",
                body=("улыбнулся", "мягко и тепло"),
                marker_end=text.index("smiled") + len("smiled"),
                origin="language_note",
                difficulty_kinds=(),
                ipa_form="smiled",
            ),
            marker_label="2",
        ),
        NumberedNote(
            1,
            LayoutNote(
                labels=("Произношение.",),
                term="colonel",
                ipa="/ˈkɜːnəl/",
                variant="uk",
                body=(),
                marker_end=text.index("colonel") + len("colonel"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
            marker_label="a",
        ),
    )
    unit = LayoutUnit(
        block_id=block.id,
        start=0,
        end=len(block.text),
        translation="Он зевнул рядом с полковником и улыбнулся.",
        speaker=None,
        notes=notes,
        continues=False,
        ends_paragraph=True,
        lines=False,
    )

    host_with_link = etree.Element(f"{{{_XHTML}}}div")
    render_unit(
        host_with_link,
        block,
        unit,
        state=_SectionState(section=section, href="Text/ch1.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
        ipa_key_href="../linguary/ipa-key.xhtml#ipa-key",
    )
    _assert_all_lang_have_xml_lang(host_with_link)

    lis = _elements(host_with_link, "li")
    assert len(lis) == 3
    # 1-part note uses <span class="lg-note-body"> instead of <p>
    single_bodies = [
        el for el in _elements(lis[0], "span") if "lg-note-body" in _classes(el)
    ]
    assert [el.text for el in single_bodies] == ["зевать"]
    assert _elements(lis[0], "p") == []
    # 2-part note preserves <p>
    assert [p.text for p in _elements(lis[1], "p")] == ["улыбнулся", "мягко и тепло"]

    # Standalone IPA group has intact span.lg-kind and sibling a.lg-ipa-key-link at the end
    ipa_group = lis[2]
    assert "lg-ipa-group" in _classes(ipa_group)
    kind = next(el for el in _elements(ipa_group, "span") if "lg-kind" in _classes(el))
    assert kind.text == "Произношение:"
    key_links = [
        a for a in _elements(ipa_group, "a") if "lg-ipa-key-link" in _classes(a)
    ]
    assert len(key_links) == 1
    assert key_links[0].get("href") == "../linguary/ipa-key.xhtml#ipa-key"
    assert key_links[0].get("title") == "Ключ к знакам транскрипции"
    assert key_links[0].text == "(ключ)"
    assert ipa_group[-1] is key_links[0]
    assert ipa_group[-2].tail == " "

    # With ipa_key_href=None, no a.lg-ipa-key-link is rendered
    host_no_link = etree.Element(f"{{{_XHTML}}}div")
    render_unit(
        host_no_link,
        block,
        unit,
        state=_SectionState(section=section, href="Text/ch1.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
        ipa_key_href=None,
    )
    assert [
        a for a in _elements(host_no_link, "a") if "lg-ipa-key-link" in _classes(a)
    ] == []

    # Verse stanza (both 1-line and 2-line) forwards ipa_key_href
    line1 = _block("Colonel stood by the gate,", block_id="l1", block_type=BlockType.POEM, order=0)
    line2 = _block("Queueing long and staying late.", block_id="l2", block_type=BlockType.POEM, order=1)
    u1 = LayoutUnit(
        block_id=line1.id,
        start=0,
        end=len(line1.text),
        translation="Полковник стоял у ворот,",
        speaker=None,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=("Произношение.",),
                    term="Colonel",
                    ipa="/ˈkɜːnəl/",
                    variant="uk",
                    body=(),
                    marker_end=len("Colonel"),
                    origin="pronunciation",
                    difficulty_kinds=(),
                    is_standalone_ipa=True,
                ),
                marker_label="a",
            ),
        ),
        continues=False,
        ends_paragraph=True,
        lines=True,
    )
    u2 = LayoutUnit(
        block_id=line2.id,
        start=0,
        end=len(line2.text),
        translation="В очереди стоял долго.",
        speaker=None,
        notes=(),
        continues=False,
        ends_paragraph=True,
        lines=True,
    )
    for pairs in ([(line1, u1)], [(line1, u1), (line2, u2)]):
        verse_host = etree.Element(f"{{{_XHTML}}}div")
        render_verse_stanza(
            verse_host,
            pairs,
            state=_SectionState(section=section, href="Text/ch1.xhtml", number=1),
            source_language="en",
            target_language="ru",
            show_ipa_variant=False,
            ipa_key_href="../linguary/ipa-key.xhtml#ipa-key",
        )
        verse_links = [
            a for a in _elements(verse_host, "a") if "lg-ipa-key-link" in _classes(a)
        ]
        assert len(verse_links) == 1
        assert verse_links[0].get("href") == "../linguary/ipa-key.xhtml#ipa-key"
        assert verse_links[0].text == "(ключ)"
        _assert_all_lang_have_xml_lang(verse_host)

    assert ".lg-ipa-key-link" in _STYLESHEET


def test_untranslated_long_unit_gets_lg_unit_long_and_backref_and_nested_epub_export_passes(
    tmp_path: Path,
) -> None:
    long_text = (
        "The colonel walked steadily down the long cobblestone street while lanterns flickered "
        "in the autumn mist and distant bells chimed across the harbour. "
        * 5
    ).strip()
    assert len(long_text) > 450
    long_block = _block(long_text, block_id="b-long", order=0, resource_path="Text/ch1.xhtml")
    doc_id = "11111111-2222-4333-8444-666666666666"
    section = DocumentSection(
        id="sec-1",
        document_id=doc_id,
        title="Chapter One",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(long_block,),
    )
    document = CanonicalDocument(
        id=doc_id,
        metadata=BookMetadata(title="Nested Book"),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    unit = LayoutUnit(
        block_id=long_block.id,
        start=0,
        end=len(long_block.text),
        translation=None,
        speaker=None,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="cobblestone",
                    ipa=None,
                    variant=None,
                    body=("булыжный",),
                    marker_end=long_text.index("cobblestone") + len("cobblestone"),
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
                marker_label="1",
            ),
            NumberedNote(
                1,
                LayoutNote(
                    labels=("Произношение.",),
                    term="colonel",
                    ipa="/ˈkɜːnəl/",
                    variant="uk",
                    body=(),
                    marker_end=long_text.index("colonel") + len("colonel"),
                    origin="pronunciation",
                    difficulty_kinds=(),
                    is_standalone_ipa=True,
                ),
                marker_label="a",
            ),
        ),
        continues=False,
        ends_paragraph=True,
        lines=False,
    )
    layout = BookLayout(
        chapters={
            section.id: ChapterLayout(
                section_id=section.id,
                number=1,
                units={long_block.id: (unit,)},
                who_is_who=(),
                review=(),
            )
        },
        legend=("Абзац оригинала всегда идёт первым.",),
        ipa_key=(IpaSymbol("ɜː", "bird /bɜːd/", "долгое «ё»"),),
        who_is_who=(),
        features=LayoutFeatures(
            has_translation=False,
            has_notes=True,
            labels=frozenset(),
            has_ipa=True,
            has_poems=False,
            has_speakers=False,
            sections=frozenset(),
            has_standalone_ipa=True,
            ipa_variants=frozenset({"uk"}),
        ),
    )
    target = tmp_path / "nested.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(target),
            layout=layout,
        )
    )
    assert verify_exported_epub(target) == ()

    with zipfile.ZipFile(target) as archive:
        ch1 = etree.fromstring(archive.read("OEBPS/Text/ch1.xhtml"))
        legend = etree.fromstring(archive.read("OEBPS/linguary/legend.xhtml"))

    units = [el for el in _elements(ch1, "div") if "lg-unit" in _classes(el)]
    assert len(units) == 1
    assert "lg-unit-long" in _classes(units[0])
    backrefs = [a for a in _elements(ch1, "a") if "lg-backref" in _classes(a)]
    assert len(backrefs) == 1 and backrefs[0].text == "↩"
    key_links = [a for a in _elements(ch1, "a") if "lg-ipa-key-link" in _classes(a)]
    assert len(key_links) == 1
    assert key_links[0].get("href") == "../linguary/ipa-key.xhtml#ipa-key"
    assert "↩" in "".join(legend.itertext())
    _assert_all_lang_have_xml_lang(ch1)
    _assert_all_lang_have_xml_lang(legend)
