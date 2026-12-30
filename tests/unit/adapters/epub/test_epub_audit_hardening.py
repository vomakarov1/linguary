"""Tests for WS-7 EPUB audit hardening: `.block`/`.lg-quote`, legend, landmarks, safe noteref/backlinks."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from lxml import etree

from linguary.adapters.epub.book_pages import LEGEND_TITLE, legend_document
from linguary.adapters.epub.reader import _BlockContext, _SectionBuilder
from linguary.adapters.epub.writer import (
    _STYLESHEET,
    EpubExportWriter,
    _ExportWarnings,
    _OpaqueSource,
    _render_chapters,
    verify_exported_epub,
)
from linguary.application.layout.book import BookLayout, ChapterLayout
from linguary.application.layout.legend import LayoutFeatures
from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.units import LayoutUnit, NumberedNote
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
    SupportStatus,
)
from linguary.domain.document import _TEXT_BLOCK_TYPES

_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def _local(element: etree._Element) -> str:
    return element.tag.rpartition("}")[2]


def _classes(element: etree._Element) -> set[str]:
    return set((element.get("class") or "").split())


def _block(
    text: str,
    *,
    block_id: str = "b-1",
    block_type: BlockType = BlockType.PARAGRAPH,
    order: int = 0,
    section_id: str = "sec-1",
) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id=section_id,
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference(
            resource_path="ch1.xhtml",
            structural_path=f"/body/*[{order + 1}]",
        ),
    )


def _note(
    number: int | None,
    body: tuple[str, ...],
    *,
    marker_end: int | None,
    term: str | None = None,
    ipa: str | None = None,
    origin: str = "language_note",
    is_standalone_ipa: bool = False,
    marker_label: str | None = None,
) -> NumberedNote:
    return NumberedNote(
        number,
        LayoutNote(
            labels=(),
            term=term,
            ipa=ipa,
            variant="uk" if ipa else None,
            body=body,
            marker_end=marker_end,
            origin=origin,
            difficulty_kinds=(),
            is_standalone_ipa=is_standalone_ipa,
        ),
        marker_label=marker_label,
    )


def _unit(
    block: DocumentBlock,
    *,
    start: int = 0,
    end: int | None = None,
    translation: str | None = None,
    notes: tuple[NumberedNote, ...] = (),
) -> LayoutUnit:
    return LayoutUnit(
        block_id=block.id,
        start=start,
        end=len(block.text) if end is None else end,
        continues=start > 0,
        ends_paragraph=(end is None or end == len(block.text)),
        translation=translation,
        speaker=None,
        notes=notes,
        lines=False,
    )


def _render_single_section(
    blocks: tuple[DocumentBlock, ...],
    units_by_block: dict[str, tuple[LayoutUnit, ...]],
) -> etree._Element:
    section = DocumentSection(
        id="sec-1",
        document_id="book-ws7",
        title="Chapter One",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=blocks,
    )
    document = CanonicalDocument(
        id="book-ws7",
        metadata=BookMetadata(title="Audit Book"),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    layout = BookLayout(
        features=LayoutFeatures(
            has_translation=True,
            has_notes=True,
            labels=frozenset(),
            has_ipa=True,
            has_poems=False,
            has_speakers=True,
            sections=frozenset(),
            has_standalone_ipa=True,
            ipa_variants=frozenset({"uk"}),
        ),
        legend=(),
        ipa_key=(),
        who_is_who=(),
        chapters={
            section.id: ChapterLayout(
                section_id=section.id,
                number=1,
                who_is_who=(),
                review=(),
                units=units_by_block,
            )
        },
    )
    request = EpubWriteRequest(
        document=document,
        target_path="out.epub",
        layout=layout,
    )
    chapters = _render_chapters(
        request,
        opaque=_OpaqueSource(None),
        warnings=_ExportWarnings(),
    )
    return chapters[0].root


def test_reader_maps_div_block_letter_to_quote_and_preserves_translatable_pipeline() -> None:
    """`<div class='block|blockquote|letter|epigraph'>` maps nested `<p>` to BlockType.QUOTE; plain `<div>` stays PARAGRAPH."""
    html = etree.fromstring(
        "<html><body>"
        '<div class="block"><div><p><i>Dear Mr Potter,</i></p></div></div>'
        '<div class="letter"><p>We are pleased to inform you.</p></div>'
        '<div class="epigraph"><p>Knowledge is power.</p></div>'
        '<div class="blockquote"><p>An inset quotation.</p></div>'
        "<div><p>Plain paragraph inside div.</p></div>"
        '<div class="chapter"><p>Another plain paragraph.</p></div>'
        "</body></html>"
    )
    body = html.find("body")
    assert body is not None

    builder = _SectionBuilder(
        book_id="book-ws7",
        section_id="sec-1",
        resource_path="ch1.xhtml",
        footnote_ids=frozenset(),
        manifest_paths=frozenset({"ch1.xhtml"}),
    )
    builder.walk(body, _BlockContext())

    assert [(b.text, b.type, b.support_status) for b in builder.blocks] == [
        ("Dear Mr Potter,", BlockType.QUOTE, SupportStatus.SUPPORTED),
        ("We are pleased to inform you.", BlockType.QUOTE, SupportStatus.SUPPORTED),
        ("Knowledge is power.", BlockType.QUOTE, SupportStatus.SUPPORTED),
        ("An inset quotation.", BlockType.QUOTE, SupportStatus.SUPPORTED),
        ("Plain paragraph inside div.", BlockType.PARAGRAPH, SupportStatus.SUPPORTED),
        ("Another plain paragraph.", BlockType.PARAGRAPH, SupportStatus.SUPPORTED),
    ]
    assert BlockType.QUOTE in _TEXT_BLOCK_TYPES


def test_layout_render_lg_quote_noteref_and_safe_backlinks_no_dangling_refs() -> None:
    """BlockType.QUOTE gets `lg-quote`; long units emit safe `noteref`/`footnote`/backlinks with 0 dangling refs."""
    quote_block = _block(
        "Dear Mr Potter, we are pleased to inform you.",
        block_id="b-quote",
        block_type=BlockType.QUOTE,
        order=0,
    )
    long_text = (
        "She looked up with a faint, mysterious smile across the quiet room while the rain "
        "tapped softly against the tall windowpanes, thinking about the long journey ahead "
        "and the strange letter resting on the wooden table beside the flickering candle. "
        "Every single word seemed to promise an unexpected adventure waiting beyond the gate."
    )
    long_translation = (
        "Она подняла взгляд со слабой, загадочной улыбкой через тихую комнату, пока дождь "
        "мягко стучал по высоким стёклам, думая о долгом путешествии впереди и странном "
        "письме, лежавшем на деревянном столе рядом с мерцающей свечой. Каждое слово "
        "словно обещало неожиданное приключение за воротами."
    )
    long_block = _block(long_text, block_id="b-long", order=1)
    short_block = _block("She gave a faint smile.", block_id="b-short", order=2)

    faint_end = long_text.index("faint") + len("faint")
    mysterious_end = long_text.index("mysterious") + len("mysterious")

    # Slice the long block slightly before the end so an out-of-slice marker_end can be tested.
    slice_end = len(long_text) - 20
    out_of_slice_end = len(long_text) - 5

    long_notes = (
        _note(1, ("слабый",), marker_end=faint_end, term="faint"),
        _note(2, ("заметка без якоря",), marker_end=None, term="orphan"),
        _note(3, ("заметка вне среза",), marker_end=out_of_slice_end, term="outside"),
        _note(
            1,
            (),
            marker_end=mysterious_end,
            term="mysterious",
            ipa="/mɪˈstɪərɪəs/",
            origin="pronunciation",
            is_standalone_ipa=True,
            marker_label="a",
        ),
        _note(None, ("Говорит Анна",), marker_end=None, origin="speaker"),
    )
    short_faint_end = short_block.text.index("faint") + len("faint")
    short_notes = (_note(1, ("слабый",), marker_end=short_faint_end, term="faint"),)

    root = _render_single_section(
        (quote_block, long_block, short_block),
        {
            quote_block.id: (_unit(quote_block, translation="Дорогой мистер Поттер..."),),
            long_block.id: (
                _unit(
                    long_block,
                    start=0,
                    end=slice_end,
                    translation=long_translation,
                    notes=long_notes,
                ),
            ),
            short_block.id: (
                _unit(short_block, translation="Она слабо улыбнулась.", notes=short_notes),
            ),
        },
    )

    units = [
        el for el in root.iter() if _local(el) == "div" and "lg-unit" in _classes(el)
    ]
    assert len(units) == 3
    quote_unit, long_unit, short_unit = units

    # 1) BlockType.QUOTE -> lg-quote
    assert "lg-quote" in _classes(quote_unit)

    # 2) Long unit has lg-unit-long, clean noteref/footnote for regular note 1 only (no backref, no IPA marker)
    assert "lg-unit-long" in _classes(long_unit)
    long_refs = [a for a in long_unit.iter() if _local(a) == "a" and "lg-ref" in _classes(a)]
    assert len(long_refs) == 1
    ref1 = long_refs[0]
    assert "lg-ref-ipa" not in _classes(ref1)
    assert ref1.get(_EPUB_TYPE) == "noteref"
    assert ref1.get("id") is None
    target_note_id = (ref1.get("href") or "").lstrip("#")

    long_lis = [li for li in long_unit.iter() if _local(li) == "li"]
    by_text = {"".join(li.itertext()): li for li in long_lis}

    li_marked = next(li for li in long_lis if li.get("id") == target_note_id)
    assert li_marked.get(_EPUB_TYPE) == "footnote"
    assert [a for a in li_marked.iter() if _local(a) == "a" and "lg-backref" in _classes(a)] == []
    assert "↩" not in "".join(long_unit.itertext())

    # 3) Negative cases: marker_end=None and out-of-slice must NOT get backref or footnote
    li_orphan = next(li for text, li in by_text.items() if "заметка без якоря" in text)
    li_outside = next(li for text, li in by_text.items() if "заметка вне среза" in text)
    for bad_li in (li_orphan, li_outside):
        assert bad_li.get(_EPUB_TYPE) is None
        assert [a for a in bad_li.iter() if _local(a) == "a" and "lg-backref" in _classes(a)] == []

    # Standalone IPA group and span must NOT get footnote, backref, or letter marker
    li_ipa_group = next(li for li in long_lis if "lg-ipa-group" in _classes(li))
    assert li_ipa_group.get(_EPUB_TYPE) is None
    for span in li_ipa_group.iter():
        if "lg-ipa-item" in _classes(span):
            assert span.get(_EPUB_TYPE) is None
    assert "".join(li_ipa_group.itertext()) == "mysterious /mɪˈstɪərɪəs/"
    assert [a for a in li_ipa_group.iter() if _local(a) == "a"] == []

    # 4) Short unit: noteref + footnote, NO backref and NO ref-* id
    assert "lg-unit-long" not in _classes(short_unit)
    short_refs = [a for a in short_unit.iter() if _local(a) == "a" and "lg-ref" in _classes(a)]
    assert len(short_refs) == 1
    assert short_refs[0].get(_EPUB_TYPE) == "noteref"
    assert short_refs[0].get("id") is None
    short_lis = [li for li in short_unit.iter() if _local(li) == "li"]
    assert len(short_lis) == 1
    assert short_lis[0].get(_EPUB_TYPE) == "footnote"
    assert [a for a in short_unit.iter() if _local(a) == "a" and "lg-backref" in _classes(a)] == []
    assert "↩" not in "".join(short_unit.itertext())

    # Global invariant: 0 dangling internal fragment links in the whole chapter
    all_ids = {el.get("id") for el in root.iter() if el.get("id")}
    for anchor in root.iter():
        if _local(anchor) == "a":
            href = anchor.get("href") or ""
            if href.startswith("#"):
                assert href[1:] in all_ids


def test_bilingual_legend_example_shows_standalone_ipa_and_separate_speaker_unit() -> None:
    """Bilingual legend example renders standalone IPA row and moves `Говорит Анна` into a separate untranslated dialogue unit."""
    doc = legend_document(
        ("Оригинал и перевод.",),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=False,
        has_translation=True,
        has_standalone_ipa=True,
        has_speakers=True,
    )

    units = [
        el for el in doc.iter() if _local(el) == "div" and "lg-unit" in _classes(el)
    ]
    assert len(units) == 2
    narrative_unit, speaker_unit = units

    tr_nodes = [el for el in narrative_unit.iter() if _local(el) == "p" and "lg-tr" in _classes(el)]
    assert len(tr_nodes) == 1
    assert "Говорит Анна" not in "".join(narrative_unit.itertext())

    ipa_ref = [
        el for el in doc.iter() if _local(el) == "span" and "lg-example-ref-ipa" in _classes(el)
    ]
    assert ipa_ref == []

    narrative_ols = [el for el in narrative_unit if _local(el) == "ol" and "lg-notes" in _classes(el)]
    narrative_uls = [el for el in narrative_unit if _local(el) == "ul" and "lg-notes-aux" in _classes(el)]
    assert len(narrative_ols) == 1
    assert len(narrative_uls) == 1
    assert narrative_ols[0].getnext() is narrative_uls[0]
    assert [el for el in narrative_ols[0].iter() if _local(el) == "p"] == []
    assert [el for el in narrative_uls[0].iter() if _local(el) == "p"] == []
    assert [el for el in narrative_ols[0].iter() if _local(el) == "li" and "lg-ipa-group" in _classes(el)] == []

    ipa_group = [
        el for el in narrative_uls[0].iter() if _local(el) == "li" and "lg-ipa-group" in _classes(el)
    ]
    assert len(ipa_group) == 1
    assert "".join(ipa_group[0].itertext()) == "mysterious /mɪˈstɪərɪəs/ — таинственный"
    gloss_spans = [
        el for el in ipa_group[0].iter() if _local(el) == "span" and "lg-ipa-gloss" in _classes(el)
    ]
    assert ["".join(el.itertext()) for el in gloss_spans] == ["таинственный"]

    # Separate untranslated dialogue unit for speaker attribution uses ul.lg-notes-aux (no ol.lg-notes).
    assert speaker_unit.get("class") == "lg-unit lg-end"
    assert [el for el in speaker_unit.iter() if _local(el) == "p" and "lg-tr" in _classes(el)] == []
    assert [el for el in speaker_unit.iter() if _local(el) == "ol"] == []
    speaker_uls = [el for el in speaker_unit if _local(el) == "ul" and "lg-notes-aux" in _classes(el)]
    assert len(speaker_uls) == 1
    speaker_srcs = [el for el in speaker_unit.iter() if _local(el) == "p" and "lg-src" in _classes(el)]
    assert len(speaker_srcs) == 1
    assert speaker_srcs[0].text == "‘Are you ready?’"
    assert speaker_srcs[0].get("lang") == "en"
    assert speaker_srcs[0].get(_XML_LANG) == "en"
    plain_lis = [
        el
        for el in speaker_uls[0].iter()
        if _local(el) == "li"
        and "lg-note-plain" in _classes(el)
        and "lg-ipa-group" not in _classes(el)
    ]
    assert len(plain_lis) == 1
    speaker_li = plain_lis[0]
    assert [el for el in speaker_li.iter() if "lg-kind" in _classes(el)] == []
    assert [child for child in speaker_li if _local(child) == "p"] == []
    speaker_bodies = [
        child for child in speaker_li if _local(child) == "span" and "lg-note-body" in _classes(child)
    ]
    assert [el.text for el in speaker_bodies] == ["Говорит Анна"]
    assert ":" not in "".join(speaker_li.itertext())

    # Without optional flags, neither standalone IPA nor speaker mini-unit is included.
    minimal = legend_document(
        ("Оригинал и перевод.",),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=False,
        has_translation=True,
        has_standalone_ipa=False,
        has_speakers=False,
    )
    assert len([el for el in minimal.iter() if _local(el) == "div" and "lg-unit" in _classes(el)]) == 1
    assert [el for el in minimal.iter() if "lg-example-ref-ipa" in _classes(el)] == []
    assert [el for el in minimal.iter() if "lg-ipa-group" in _classes(el)] == []
    assert "Говорит Анна" not in "".join(minimal.itertext())


def test_writer_frontmatter_landmark_blockquote_css_reset_and_epubcheck_usage_zero(
    tmp_path: Path,
) -> None:
    """Exported EPUB emits `frontmatter` landmark for legend, resets `blockquote` CSS, and passes `epubcheck --usage`."""
    compact_css = re.sub(r"\s+", " ", _STYLESHEET)
    assert "blockquote { margin: 0.8em 0; padding: 0; }" in compact_css
    assert ".lg-quote { margin-left: 1.2em; margin-right: 1.2em; }" in compact_css
    assert ".lg-quote > .lg-src { text-indent: 0; }" in compact_css
    assert "a.lg-backref" not in compact_css
    assert ".lg-ipa-key-link" not in compact_css
    assert "a.lg-ref-ipa" not in compact_css
    assert ".linguary-pronunciation-sources" not in compact_css

    doc_id = "11111111-2222-4333-8444-555555555555"
    cover = DocumentSection(
        id="sec-cover",
        document_id=doc_id,
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(_block("Audit Book", block_id="cov-h", block_type=BlockType.HEADING, section_id="sec-cover"),),
    )
    long_text = (
        "She looked up with a faint, mysterious smile across the quiet room while the rain "
        "tapped softly against the tall windowpanes, thinking about the long journey ahead "
        "and the strange letter resting on the wooden table beside the flickering candle. "
        "Every single word seemed to promise an unexpected adventure waiting beyond the gate."
    )
    long_tr = (
        "Она подняла взгляд со слабой, загадочной улыбкой через тихую комнату, пока дождь "
        "мягко стучал по высоким стёклам, думая о долгом путешествии впереди и странном "
        "письме, лежавшем на деревянном столе рядом с мерцающей свечой. Каждое слово "
        "словно обещало неожиданное приключение за воротами."
    )
    h1 = _block("Chapter One", block_id="c1-h", block_type=BlockType.HEADING, order=0, section_id="sec-ch1")
    quote_b = _block("Dear Mr Potter,", block_id="c1-q", block_type=BlockType.QUOTE, order=1, section_id="sec-ch1")
    long_b = _block(long_text, block_id="c1-p", block_type=BlockType.PARAGRAPH, order=2, section_id="sec-ch1")

    ch1 = DocumentSection(
        id="sec-ch1",
        document_id=doc_id,
        title="Chapter One",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=(h1, quote_b, long_b),
    )
    document = CanonicalDocument(
        id=doc_id,
        metadata=BookMetadata(title="Audit Book", authors=("Test Author",)),
        source_language="en",
        target_language="ru",
        sections=(cover, ch1),
    )

    faint_end = long_text.index("faint") + len("faint")
    mysterious_end = long_text.index("mysterious") + len("mysterious")
    layout = BookLayout(
        features=LayoutFeatures(
            has_translation=True,
            has_notes=True,
            labels=frozenset(),
            has_ipa=True,
            has_poems=False,
            has_speakers=True,
            sections=frozenset({"who_is_who"}),
            has_standalone_ipa=True,
            ipa_variants=frozenset({"uk"}),
        ),
        legend=("Оригинал и перевод под ним.",),
        ipa_key=(),
        who_is_who=(
            WhoEntry(
                "Anna",
                "Анна",
                ConceptType.PERSON,
                "Главная героиня.",
                None,
                1,
            ),
        ),
        chapters={
            ch1.id: ChapterLayout(
                section_id=ch1.id,
                number=1,
                who_is_who=(),
                review=(),
                units={
                    h1.id: (_unit(h1, translation="Глава первая"),),
                    quote_b.id: (_unit(quote_b, translation="Дорогой мистер Поттер,"),),
                    long_b.id: (
                        _unit(
                            long_b,
                            translation=long_tr,
                            notes=(
                                _note(1, ("слабый", "едва заметный"), marker_end=faint_end, term="faint"),
                                _note(2, ("без якоря",), marker_end=None, term="orphan"),
                                _note(
                                    1,
                                    (),
                                    marker_end=mysterious_end,
                                    term="mysterious",
                                    ipa="/mɪˈstɪərɪəs/",
                                    origin="pronunciation",
                                    is_standalone_ipa=True,
                                    marker_label="a",
                                ),
                                _note(None, ("Говорит Анна",), marker_end=None, origin="speaker"),
                            ),
                        ),
                    ),
                },
            )
        },
    )

    out_path = tmp_path / "ws7-audit.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(out_path),
            layout=layout,
        )
    )
    assert verify_exported_epub(out_path) == ()

    with zipfile.ZipFile(out_path) as archive:
        nav_root = etree.fromstring(archive.read("OEBPS/nav.xhtml"))
        ch1_root = etree.fromstring(archive.read("OEBPS/ch1.xhtml"))
        css_text = archive.read("OEBPS/linguary.css").decode("utf-8")
        xhtml_roots = [
            etree.fromstring(archive.read(name))
            for name in archive.namelist()
            if name.endswith(".xhtml")
        ]

    # Global MR H1 invariant across all EPUB XHTML documents (including legend.xhtml and ch1.xhtml):
    # 0 <p> inside .lg-notes li and .lg-notes-aux li; ol.lg-notes holds only numbered items;
    # ul.lg-notes-aux holds only unnumbered/IPA/speaker items.
    found_ol = 0
    found_ul = 0
    for doc_root in xhtml_roots:
        for el in doc_root.iter():
            classes = _classes(el)
            if _local(el) == "ol" and "lg-notes" in classes:
                found_ol += 1
                for li in el:
                    assert _local(li) == "li"
                    assert [p for p in li.iter() if _local(p) == "p"] == []
                    assert "lg-note-plain" not in _classes(li)
                    assert "lg-ipa-group" not in _classes(li)
                    assert any(_local(s) == "span" and "lg-num" in _classes(s) for s in li)
            elif _local(el) == "ul" and "lg-notes-aux" in classes:
                found_ul += 1
                for li in el:
                    assert _local(li) == "li"
                    assert [p for p in li.iter() if _local(p) == "p"] == []
                    assert not any(_local(s) == "span" and "lg-num" in _classes(s) for s in li)
    assert found_ol >= 2
    assert found_ul >= 3

    # Exported static HTML preserves the same MR H1 invariant (0 <p> inside .lg-notes li / .lg-notes-aux li).
    from lxml import html as lxml_html

    from linguary.adapters.epub.html_exporter import export_epub_to_html

    html_export = export_epub_to_html(out_path, tmp_path / "html-out")
    html_tree = lxml_html.fromstring(Path(html_export["index_path"]).read_text(encoding="utf-8"))
    assert html_tree.xpath('//ol[@class="lg-notes"]//li//p | //ul[@class="lg-notes-aux"]//li//p') == []
    assert len(html_tree.xpath('//ol[@class="lg-notes"]')) == found_ol
    assert len(html_tree.xpath('//ul[@class="lg-notes-aux"]')) == found_ul

    navs = [el for el in nav_root.iter() if _local(el) == "nav"]
    landmarks_nav = next(n for n in navs if "landmarks" in (n.get(_EPUB_TYPE) or "").split())
    lm_pairs = [
        (a.get(_EPUB_TYPE), a.get("href"), a.text)
        for a in landmarks_nav.iter()
        if _local(a) == "a"
    ]
    assert lm_pairs == [
        ("cover", "cover.xhtml", "Cover"),
        ("frontmatter", "linguary/legend.xhtml", LEGEND_TITLE),
        ("bodymatter", "ch1.xhtml", "Start of Content"),
        ("backmatter", "linguary/who-is-who.xhtml", "Кто есть кто"),
    ]
    assert "blockquote { margin: 0.8em 0; padding: 0; }" in re.sub(r"\s+", " ", css_text)

    # Verify blockquote wraps lg-quote and no screen-only backrefs or (ключ) links leak into ch1.xhtml
    assert any(_local(el) == "blockquote" for el in ch1_root.iter())
    assert not any(_local(el) == "a" and "lg-backref" in _classes(el) for el in ch1_root.iter())
    assert "↩" not in "".join(ch1_root.itertext())
    assert "(ключ)" not in "".join(ch1_root.itertext())

    epubcheck = shutil.which("epubcheck") or (
        "/opt/homebrew/bin/epubcheck"
        if Path("/opt/homebrew/bin/epubcheck").is_file()
        else None
    )
    if epubcheck is not None:
        report_path = tmp_path / "epubcheck.json"
        proc = subprocess.run(
            [epubcheck, "--usage", "--json", str(report_path), str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checker = report["checker"]
        assert (
            checker["nFatal"],
            checker["nError"],
            checker["nWarning"],
            checker["nUsage"],
        ) == (0, 0, 0, 0), f"epubcheck messages: {report.get('messages')}\nstderr: {proc.stderr}"
