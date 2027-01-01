"""Integration tests for stanza-level verse rendering in EPUB writer (`render_verse_stanza`)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZipFile

from epub_builder import build_epub, xhtml_document
from lxml import etree  # ty: ignore[missing-module-member]
import pytest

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


def _export_poem_lines(
    tmp_path: Path,
    name: str,
    lines: list[str],
    *,
    translations: list[str] | None = None,
    notes_by_index: dict[int, tuple[NumberedNote, ...]] | None = None,
    quoted: bool = False,
) -> tuple[Path, list[etree._Element]]:
    source_epub = tmp_path / f"{name}.epub"
    body_html = "\n".join(
        f'<p id="line-{idx + 1}">{line}</p>' for idx, line in enumerate(lines)
    )
    if quoted:
        body_html = (
            '<ul><li id="supply">Pack a lantern.</li></ul>'
            f'<div class="block">{body_html}'
            '<p id="quote-prose">The keeper locked the boathouse for the winter.</p></div>'
        )
    chapter_xhtml = xhtml_document(
        f"<h1>Chapter 1</h1>\n<p id='intro'>Intro line.</p>\n{body_html}\n<p id='outro'>Outro line.</p>",
        title="Chapter 1",
    )
    build_epub(
        source_epub,
        title=f"Verse {name}",
        identifier=uuid5(NAMESPACE_URL, name).urn,
        documents={"ch1.xhtml": chapter_xhtml},
        toc=(("ch1.xhtml", "Chapter 1"),),
    )
    read = EbookLibEpubReader().read(
        EpubReadRequest(book_id=f"book-{name}", source_path=str(source_epub), target_language="ru")
    )
    document = read.document
    section = document.ordered_sections[0]
    line_ids = {f"line-{idx + 1}" for idx in range(len(lines))}
    updated_blocks: list[DocumentBlock] = []
    poem_blocks: list[DocumentBlock] = []
    for block in section.ordered_blocks:
        if block.source_reference.element_id in line_ids:
            if quoted:
                assert block.type is BlockType.QUOTE
            pb = block if quoted else replace(block, type=BlockType.POEM)
            updated_blocks.append(pb)
            poem_blocks.append(pb)
        else:
            updated_blocks.append(block)
    section = replace(section, blocks=tuple(updated_blocks))
    document = replace(document, sections=(section,))

    units: dict[str, tuple[LayoutUnit, ...]] = {}
    results: dict[str, BlockProcessingResult] = {}
    for idx, pb in enumerate(poem_blocks):
        tr = translations[idx] if translations is not None else f"Строка перевода {idx + 1}"
        units[pb.id] = (
            LayoutUnit(
                block_id=pb.id,
                start=0,
                end=len(pb.text),
                translation=tr,
                speaker=None,
                notes=(notes_by_index or {}).get(idx, ()),
                continues=False,
                ends_paragraph=True,
                lines=True,
            ),
        )
        results[pb.id] = BlockProcessingResult(
            block_id=pb.id,
            treatment=BlockTreatment.TRANSLATE if tr else BlockTreatment.READ_AS_IS,
            translated_text=tr,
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
            has_notes=bool(notes_by_index),
            labels=frozenset(),
            has_ipa=False,
            has_poems=True,
            has_speakers=False,
            sections=frozenset(),
        ),
    )
    out_epub = tmp_path / f"{name}_out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            source_epub_path=str(source_epub),
            target_path=str(out_epub),
            block_results=results,
            layout=layout,
        )
    )
    assert verify_exported_epub(str(out_epub)) == ()
    root = _read_chapter_xml(out_epub)
    poem_divs = [
        el
        for el in root.iter()
        if _local(el) == "div" and "lg-poem" in (el.get("class") or "").split()
    ]
    return out_epub, poem_divs


def _chunk_line_counts(poem_divs: list[etree._Element]) -> list[int]:
    counts: list[int] = []
    for div in poem_divs:
        src = next(
            el for el in div if _local(el) == "p" and "lg-src" in (el.get("class") or "").split()
        )
        counts.append(1 + sum(1 for el in src.iter() if _local(el) == "br"))
    return counts


def test_chunk_verse_stanza_12_line_hogwarts_song_splits_on_quatrains(tmp_path: Path) -> None:
    """12-line song in outer single quotes splits on quatrain boundaries (4+4+4 or 8+4), never 6+6."""
    lines = [
        "‘Hogwarts, Hogwarts, Hoggy Warty Hogwarts,",
        "Teach us something please,",
        "Whether we be old and bald",
        "Or young with scabby knees,",
        "Our heads could do with filling",
        "With some interesting stuff,",
        "For now they’re bare and full of air,",
        "Dead flies and bits of fluff,",
        "So teach us things worth knowing,",
        "Bring back what we’ve forgot,",
        "Just do your best, we’ll do the rest,",
        "And learn until our brains all rot.’",
    ]
    notes_by_index = {
        0: (NumberedNote(1, _note("Hoggy", "поросячий", 26)),),
        3: (NumberedNote(1, _note("knees", "колени", 25)),),
        8: (NumberedNote(1, _note("knowing", "знание", 32)),),
        11: (NumberedNote(1, _note("rot", "гнить", 35)),),
    }
    # Put italic tags in translation to ensure chunking ignores translation markup.
    translations = [f"<i>Перевод строки {i + 1},</i>" for i in range(12)]
    _, poem_divs = _export_poem_lines(
        tmp_path,
        "hogwarts12",
        lines,
        translations=translations,
        notes_by_index=notes_by_index,
    )
    counts = _chunk_line_counts(poem_divs)
    assert counts in ([4, 4, 4], [8, 4], [4, 8])
    assert counts != [6, 6]

    # All 12 line anchors preserved across chunks.
    all_ids = {el.get("id") for div in poem_divs for el in div.iter() if el.get("id")}
    assert {f"line-{i}" for i in range(1, 13)} <= all_ids

    # lg-cont on chunks 2..m, lg-end only on last chunk.
    for idx, div in enumerate(poem_divs):
        classes = set((div.get("class") or "").split())
        assert ("lg-cont" in classes) is (idx > 0)
        assert ("lg-end" in classes) is (idx == len(poem_divs) - 1)
        # Notes renumbered 1..k inside each chunk.
        src = next(el for el in div if _local(el) == "p" and "lg-src" in (el.get("class") or "").split())
        refs = [el for el in src.iter() if _local(el) == "a" and "lg-ref" in (el.get("class") or "").split()]
        assert ["".join(ref.itertext()) for ref in refs] == [str(n) for n in range(1, len(refs) + 1)]


def test_chunk_verse_stanza_16_line_riddle_with_colon_splits_8_plus_8(tmp_path: Path) -> None:
    """16-line Snape-style riddle ending line 8 with ':' splits symmetrically 8+8."""
    lines = [
        "Danger lies before you, while safety lies behind,",
        "Two of us will help you, whichever you would find,",
        "One among us seven will let you move ahead,",
        "Another will transport the drinker back instead,",
        "Two among our number hold only nettle wine,",
        "Three of us are killers, waiting hidden in line.",
        "Choose, unless you wish to stay here for evermore,",
        "To help you in your choice, we give you these clues four:",
        "First, however slyly the poison tries to hide",
        "You will always find some on nettle wine’s left side;",
        "Second, different are those who stand at either end,",
        "But if you would move onwards, neither is your friend;",
        "Third, as you see clearly, all are different size,",
        "Neither dwarf nor giant holds death in their insides;",
        "Fourth, the second left and the second on the right",
        "Are twins once you taste them, though different at first sight.",
    ]
    _, poem_divs = _export_poem_lines(tmp_path, "riddle16", lines)
    assert _chunk_line_counts(poem_divs) == [8, 8]
    all_ids = {el.get("id") for div in poem_divs for el in div.iter() if el.get("id")}
    assert {f"line-{i}" for i in range(1, 17)} <= all_ids


def test_chunk_verse_stanza_32_line_sorting_hat_song_splits_on_quatrains(tmp_path: Path) -> None:
    """32-line Sorting Hat song in outer quotes splits cleanly on quatrain boundaries (4 or 8 lines)."""
    lines: list[str] = []
    for stanza_idx in range(8):
        prefix = "‘" if stanza_idx == 0 else ""
        suffix = "’" if stanza_idx == 7 else ""
        lines.extend(
            [
                f"{prefix}Stanza {stanza_idx + 1} first line here,",
                f"Stanza {stanza_idx + 1} second line there,",
                f"Stanza {stanza_idx + 1} third line near,",
                f"Stanza {stanza_idx + 1} closes clear.{suffix}",
            ]
        )
    _, poem_divs = _export_poem_lines(tmp_path, "hat32", lines)
    counts = _chunk_line_counts(poem_divs)
    assert sum(counts) == 32
    assert all(count in (4, 8) for count in counts)
    all_ids = {el.get("id") for div in poem_divs for el in div.iter() if el.get("id")}
    assert {f"line-{i}" for i in range(1, 33)} <= all_ids


def test_chunk_verse_stanza_computes_lg_unit_long_per_chunk(tmp_path: Path) -> None:
    """lg-unit-long is computed from each chunk's own visual volume, not the whole stanza."""
    lines = [
        "First line of the opening verse,",
        "Second line of the opening verse,",
        "Third line of the opening verse,",
        "Fourth line of the opening verse.",
        "Fifth line of the middle verse,",
        "Sixth line of the middle verse,",
        "Seventh line of the middle verse,",
        "Eighth line of the middle verse.",
        "Short one,",
        "Short two,",
        "Short three,",
        "Short four.",
    ]
    translations = [
        "Первая строка стиха,",
        "Вторая строка стиха,",
        "Третья строка стиха,",
        "Четвёртая строка стиха.",
        "Пятая строка стиха,",
        "Шестая строка стиха,",
        "Седьмая строка стиха,",
        "Восьмая строка стиха.",
        None,
        None,
        None,
        None,
    ]
    _, poem_divs = _export_poem_lines(
        tmp_path,
        "per_chunk_long",
        lines,
        translations=translations,  # type: ignore[arg-type]
    )
    assert _chunk_line_counts(poem_divs) == [8, 4]
    assert "lg-unit-long" in (poem_divs[0].get("class") or "").split()
    assert "lg-unit-long" not in (poem_divs[-1].get("class") or "").split()


def test_render_verse_stanza_propagates_center_class_only_when_all_chunk_blocks_centered(
    tmp_path: Path,
) -> None:
    """`render_verse_stanza` adds `center` iff every block in a chunk carries `align='center'`."""
    source_epub = tmp_path / "centered_verse.epub"
    chapter_xhtml = xhtml_document(
        """
        <h1>Chapter 1</h1>
        <p id="c1" class="center">First centered line,</p>
        <p id="c2" class="center">Second centered line.</p>
        <p id="sep">Prose paragraph between stanzas.</p>
        <p id="m1" class="center">Mixed centered line,</p>
        <p id="m2">Mixed plain line.</p>
        """,
        title="Chapter 1",
    )
    build_epub(
        source_epub,
        title="Centered Verse",
        documents={"ch1.xhtml": chapter_xhtml},
        toc=(("ch1.xhtml", "Chapter 1"),),
    )
    read = EbookLibEpubReader().read(
        EpubReadRequest(book_id="book-center", source_path=str(source_epub), target_language="ru")
    )
    document = read.document
    section = document.ordered_sections[0]
    updated_blocks = [
        replace(b, type=BlockType.POEM)
        if b.source_reference.element_id in {"c1", "c2", "m1", "m2"}
        else b
        for b in section.ordered_blocks
    ]
    section = replace(section, blocks=tuple(updated_blocks))
    document = replace(document, sections=(section,))

    out_epub = tmp_path / "centered_verse_out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            source_epub_path=str(source_epub),
            target_path=str(out_epub),
            block_results={},
        )
    )
    assert verify_exported_epub(str(out_epub)) == ()
    root = _read_chapter_xml(out_epub)
    poem_divs = [
        el
        for el in root.iter()
        if _local(el) == "div" and "lg-poem" in (el.get("class") or "").split()
    ]
    assert len(poem_divs) == 2
    assert "center" in (poem_divs[0].get("class") or "").split()
    assert "center" not in (poem_divs[1].get("class") or "").split()


def test_chunk_verse_stanza_with_british_possessive_apostrophe_in_outer_quotes(
    tmp_path: Path,
) -> None:
    """Outer framing quotes stay recognized when line 1 contains `Dursleys’ ` possessive apostrophe."""
    lines = [
        "‘Past the Dursleys’ garden gate,",
        "Where the owls arrive so late,",
        "Every letter flies upright,",
        "Shining silver in the night,",
        "Through the chimney sparks awake,",
        "While the shutters start to shake,",
        "Counting days until the train,",
        "Calls us back to school again,",
        "Over hill and misty moor,",
        "Waiting by the castle door,",
        "Raise your voices loud and clear,",
        "Welcome back another year.’",
    ]
    _, poem_divs = _export_poem_lines(tmp_path, "dursleys_song", lines)
    counts = _chunk_line_counts(poem_divs)
    assert counts in ([4, 4, 4], [8, 4], [4, 8])




@pytest.mark.parametrize("line_count", [8, 12, 32])
def test_export_quoted_verse_as_stanzas(tmp_path: Path, line_count: int) -> None:
    lines = [
        line
        for verse in range(line_count // 4)
        for line in (
            f"At bell {verse + 1} the ferryman rows,",
            "A lamp in the harbor gleams,",
            "The wind through the reeds softly blows,",
            "And the river carries our dreams.",
        )
    ]
    notes = {
        index: (NumberedNote(1, _note(line.split()[0], "Подсказка", len(line.split()[0]))),)
        for index, line in enumerate(lines)
        if index % 4 in (0, 1)
    }
    epub, stanzas = _export_poem_lines(
        tmp_path, f"quoted_{line_count}", lines, notes_by_index=notes, quoted=True
    )

    counts = _chunk_line_counts(stanzas)
    assert sum(counts) == line_count
    assert all(count in (4, 8) for count in counts)
    assert (len(stanzas) == 1) is (line_count == 8)

    quote = stanzas[0].getparent()
    assert _local(quote) == "blockquote"
    assert all(stanza.getparent() is quote for stanza in stanzas)
    assert _local(quote.getprevious()) == "ul"

    root = _read_chapter_xml(epub)
    assert _local(root.xpath('//*[@id="supply"]')[0].getparent()) == "li"
    prose = root.xpath('//*[@id="quote-prose"]')[0]
    assert not prose.xpath('ancestor::div[contains(@class, "lg-poem")]')
    assert prose.xpath('ancestor::*[local-name()="blockquote"]')
    all_ids = {el.get("id") for stanza in stanzas for el in stanza.iter()}
    assert {f"line-{i}" for i in range(1, line_count + 1)} <= all_ids

    for stanza, count in zip(stanzas, counts, strict=True):
        assert {"lg-unit", "lg-poem", "lg-poem-stanza", "lg-quote"} <= set(
            stanza.get("class", "").split()
        )
        translation = stanza.xpath('./*[contains(@class, "lg-tr")]')[0]
        assert len(translation.xpath('./*[local-name()="br"]')) == count - 1
        refs = stanza.xpath('.//*[contains(@class, "lg-ref")]')
        assert ["".join(ref.itertext()) for ref in refs] == [
            str(i) for i in range(1, count // 2 + 1)
        ]
        note_ids = {li.get("id") for li in stanza.xpath('.//*[local-name()="li"]')}
        assert {ref.get("href").removeprefix("#") for ref in refs} == note_ids
