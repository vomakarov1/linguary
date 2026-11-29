"""Integration tests for stanza-level verse rendering in EPUB writer (`render_verse_stanza`)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

from epub_builder import build_epub, xhtml_document
from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub import EbookLibEpubReader, EpubExportWriter, verify_exported_epub
from linguary.application.layout.book import BookLayout, ChapterLayout
from linguary.application.layout.legend import LayoutFeatures
from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.units import LayoutUnit, NumberedNote
from linguary.application.ports.epub import EpubReadRequest, EpubWriteRequest
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    SupportStatus,
)

_XHTML_NS = "http://www.w3.org/1999/xhtml"


def _local(el: etree._Element) -> str:
    tag = el.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def _read_chapter_xml(epub_path: Path, name_fragment: str = "ch1") -> etree._Element:
    with ZipFile(epub_path) as archive:
        target = next(name for name in archive.namelist() if name_fragment in name and name.endswith(".xhtml"))
        return etree.fromstring(archive.read(target))


def _note(term: str, body: str, marker_end: int) -> LayoutNote:
    return LayoutNote(
        labels=(),
        term=term,
        ipa=None,
        variant=None,
        body=(body,),
        marker_end=marker_end,
        origin="hint",
        difficulty_kinds=(),
    )


def test_render_verse_stanza_groups_poem_lines_renumbers_notes_and_preserves_anchors(
    tmp_path: Path,
) -> None:
    """Adjacent verse blocks render in one div.lg-unit.lg-poem with 1..k notes and all line ids preserved."""
    source_epub = tmp_path / "verse.epub"
    chapter_xhtml = xhtml_document(
        """
        <h1>Chapter 1</h1>
        <p id="p-intro">The hat began to sing.</p>
        <p id="line-1">Oh you may not think I am pretty,</p>
        <p id="line-2">But do not judge on what you see,</p>
        <p id="line-3">I will eat myself if you can find,</p>
        <p id="line-4">A smarter hat than me.</p>
        <p id="p-outro">Everyone applauded loudly.</p>
        """,
        title="Chapter 1",
    )
    build_epub(
        source_epub,
        title="Verse Test",
        documents={"ch1.xhtml": chapter_xhtml},
        toc=(("ch1.xhtml", "Chapter 1"),),
    )
    read = EbookLibEpubReader().read(
        EpubReadRequest(book_id="book-1", source_path=str(source_epub), target_language="ru")
    )
    document = read.document
    section = document.ordered_sections[0]

    # Mark the 4 stanza lines as POEM blocks to exercise explicit POEM stanza grouping too.
    blocks = []
    stanza_blocks: list[DocumentBlock] = []
    for block in section.ordered_blocks:
        if block.source_reference.element_id in {"line-1", "line-2", "line-3", "line-4"}:
            poem_block = replace(block, type=BlockType.POEM)
            blocks.append(poem_block)
            stanza_blocks.append(poem_block)
        else:
            blocks.append(block)
    section = replace(section, blocks=tuple(blocks))
    document = replace(document, sections=(section,))

    units: dict[str, tuple[LayoutUnit, ...]] = {}
    results: dict[str, BlockProcessingResult] = {}
    translations = [
        "Пусть на вид я вовсе не красива,",
        "Но по виду не суди меня,",
        "Я сама себя бы проглотила,",
        "Если шляпу сыщешь ты умней.",
    ]
    note_specs = {
        0: (NumberedNote(1, _note("pretty", "красивый", len(stanza_blocks[0].text))),),
        1: (NumberedNote(1, _note("judge", "судить", stanza_blocks[1].text.index("judge") + len("judge"))),),
        3: (NumberedNote(1, _note("smarter", "умнее", stanza_blocks[3].text.index("smarter") + len("smarter"))),),
    }
    for idx, sb in enumerate(stanza_blocks):
        units[sb.id] = (
            LayoutUnit(
                block_id=sb.id,
                start=0,
                end=len(sb.text),
                translation=translations[idx],
                speaker=None,
                notes=note_specs.get(idx, ()),
                continues=False,
                ends_paragraph=True,
                lines=True,
            ),
        )
        results[sb.id] = BlockProcessingResult(
            block_id=sb.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text=translations[idx],
        )

    layout = BookLayout(
        chapters={
            section.id: ChapterLayout(
                section_id=section.id,
                number=1,
                units=units,
                who_is_who=(),
                review=(),
            )
        },
        legend=(),
        ipa_key=(),
        who_is_who=(),
        features=LayoutFeatures(
            has_translation=True,
            has_notes=True,
            labels=frozenset(),
            has_ipa=False,
            has_poems=True,
            has_speakers=False,
            sections=frozenset(),
        ),
    )

    out_epub = tmp_path / "verse_out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            source_epub_path=str(source_epub),
            target_path=str(out_epub),
            block_results=results,
            layout=layout,
        )
    )
    verify_exported_epub(str(out_epub))

    root = _read_chapter_xml(out_epub)
    poem_divs = [
        el
        for el in root.iter()
        if _local(el) == "div" and "lg-poem" in (el.get("class") or "").split()
    ]
    assert len(poem_divs) == 1
    stanza_div = poem_divs[0]

    # All 4 line anchors preserved (EPUBCheck RSC-012 protection).
    ids_in_stanza = {el.get("id") for el in stanza_div.iter() if el.get("id")}
    assert {"line-1", "line-2", "line-3", "line-4"} <= ids_in_stanza

    # One p.lg-src with 3 <br/>, one p.lg-tr with 3 <br/>, one ol.lg-notes.
    src_ps = [el for el in stanza_div if _local(el) == "p" and "lg-src" in (el.get("class") or "").split()]
    tr_ps = [el for el in stanza_div if _local(el) == "p" and "lg-tr" in (el.get("class") or "").split()]
    note_lists = [el for el in stanza_div if _local(el) == "ol" and "lg-notes" in (el.get("class") or "").split()]
    assert len(src_ps) == 1
    assert len(tr_ps) == 1
    assert len(note_lists) == 1
    assert sum(1 for el in src_ps[0].iter() if _local(el) == "br") == 3
    assert sum(1 for el in tr_ps[0].iter() if _local(el) == "br") == 3

    # Notes renumbered sequentially 1, 2, 3 (no duplicate 1, 1) with matching hrefs and unique ids.
    refs = [el for el in src_ps[0].iter() if _local(el) == "a" and "lg-ref" in (el.get("class") or "").split()]
    assert ["".join(ref.itertext()) for ref in refs] == ["1", "2", "3"]
    ref_targets = [ref.get("href", "").lstrip("#") for ref in refs]
    assert len(set(ref_targets)) == 3

    note_items = [el for el in note_lists[0] if _local(el) == "li"]
    assert [li.get("id") for li in note_items] == ref_targets
    nums = [
        "".join(span.itertext())
        for li in note_items
        for span in li
        if _local(span) == "span" and span.get("class") == "lg-num"
    ]
    assert nums == ["1", "2", "3"]


def test_render_verse_stanza_skips_preserve_opaque_and_does_not_mix_quote_and_paragraph(
    tmp_path: Path,
) -> None:
    """PRESERVE_OPAQUE blocks break stanza runs and QUOTE is never merged with PARAGRAPH."""
    source_epub = tmp_path / "opaque_verse.epub"
    chapter_xhtml = xhtml_document(
        """
        <h1>Chapter 1</h1>
        <blockquote id="q1"><p>First quoted line without period</p></blockquote>
        <p id="l1">First verse line without period</p>
        <p id="l2">Second verse line without period</p>
        <p id="l3">Third verse line closes cleanly.</p>
        """,
        title="Chapter 1",
    )
    build_epub(
        source_epub,
        title="Opaque Verse",
        documents={"ch1.xhtml": chapter_xhtml},
        toc=(("ch1.xhtml", "Chapter 1"),),
    )
    read = EbookLibEpubReader().read(
        EpubReadRequest(book_id="book-1", source_path=str(source_epub), target_language="ru")
    )
    document = read.document
    section = document.ordered_sections[0]

    # Mark l2 as PRESERVE_OPAQUE: l1, l2, l3 must NOT collapse into one stanza.
    updated_blocks = []
    for block in section.ordered_blocks:
        if block.source_reference.element_id == "l2":
            updated_blocks.append(
                replace(block, type=BlockType.POEM, support_status=SupportStatus.PRESERVE_OPAQUE)
            )
        elif block.source_reference.element_id in {"l1", "l3"}:
            updated_blocks.append(replace(block, type=BlockType.POEM))
        else:
            updated_blocks.append(block)
    section = replace(section, blocks=tuple(updated_blocks))
    document = replace(document, sections=(section,))

    out_epub = tmp_path / "opaque_verse_out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            source_epub_path=str(source_epub),
            target_path=str(out_epub),
            block_results={},
        )
    )
    verify_exported_epub(str(out_epub))

    root = _read_chapter_xml(out_epub)
    # QUOTE stays in blockquote, separate from paragraph/poem blocks.
    blockquotes = [el for el in root.iter() if _local(el) == "blockquote"]
    assert len(blockquotes) == 1
    assert "First quoted line" in "".join(blockquotes[0].itertext())
    # PRESERVE_OPAQUE l2 was kept as its raw <p id="l2">, not merged into a div.lg-poem.
    poem_divs = [
        el
        for el in root.iter()
        if _local(el) == "div" and "lg-poem" in (el.get("class") or "").split()
    ]
    for div in poem_divs:
        assert "Second verse line" not in "".join(div.itertext())
    opaque_p = next(el for el in root.iter() if el.get("id") == "l2")
    assert _local(opaque_p) == "p"
