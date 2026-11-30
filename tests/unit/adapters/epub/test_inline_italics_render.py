"""Unit and EPUBCheck tests for safe inline italic rendering (`<i>…</i>`) in EPUB export."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest
from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub import EpubExportWriter, verify_exported_epub
from linguary.adapters.epub.layout_render import (
    _LONG_UNIT_CHAR_LIMIT,
    _is_long_unit,
    _stanza_visual_volume,
)
from linguary.adapters.epub.writer import (
    _ExportWarnings,
    _OpaqueSource,
    _render_chapters,
)
from linguary.application.layout.book import BookLayout, ChapterLayout
from linguary.application.layout.legend import LayoutFeatures
from linguary.application.layout.units import LayoutUnit
from linguary.application.ports.epub import EpubWriteRequest
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    InlineAnnotation,
    InlineAnnotationType,
    SourceReference,
)

_XHTML = "http://www.w3.org/1999/xhtml"
_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"


def _local(el: etree._Element) -> str:
    tag = el.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def _classes(el: etree._Element) -> set[str]:
    return set((el.get("class") or "").split())


def _elements(root: etree._Element, tag: str) -> list[etree._Element]:
    return [node for node in root.iter() if node.tag == f"{{{_XHTML}}}{tag}"]


def _block(
    text: str,
    *,
    block_id: str = "block-1",
    block_type: BlockType = BlockType.PARAGRAPH,
    order: int = 0,
    annotations: tuple[InlineAnnotation, ...] = (),
) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id="sec-1",
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter.xhtml", structural_path=f"/body/*[{order + 1}]"
        ),
        inline_annotations=annotations,
    )


def _unit(
    block: DocumentBlock,
    *,
    translation: str | None = None,
    lines: bool = False,
) -> LayoutUnit:
    return LayoutUnit(
        block_id=block.id,
        start=0,
        end=len(block.text),
        translation=translation,
        speaker=None,
        notes=(),
        continues=False,
        ends_paragraph=True,
        lines=lines or block.type is BlockType.POEM,
    )


def _render_chapter(
    blocks: tuple[DocumentBlock, ...],
    units: dict[str, tuple[LayoutUnit, ...]],
) -> etree._Element:
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=blocks,
    )
    document = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Story"),
        source_language="en",
        target_language="ru",
        sections=(section,),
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
            has_notes=False,
            labels=frozenset(),
            has_ipa=False,
            has_poems=any(b.type is BlockType.POEM for b in blocks),
            has_speakers=False,
            sections=frozenset(),
        ),
    )
    request = EpubWriteRequest(
        document=document,
        target_path="unused.epub",
        block_results={},
        layout=layout,
    )
    rendered = _render_chapters(
        request, opaque=_OpaqueSource(None), warnings=_ExportWarnings()
    )
    return rendered[0].root


def _translation_paragraphs(root: etree._Element) -> list[etree._Element]:
    return [node for node in _elements(root, "p") if "lg-tr" in _classes(node)]


def test_render_unit_renders_valid_italics_as_xhtml_i_nodes() -> None:
    block = _block("Never say that, because x < y and 2 < 3.")
    root = _render_chapter(
        (block,),
        {block.id: (_unit(block, translation="<i>Никогда</i> не говори <i>так</i>, x < y и 2 < 3."),)},
    )
    tr, = _translation_paragraphs(root)
    italics = _elements(tr, "i")
    assert [el.text for el in italics] == ["Никогда", "так"]
    assert "".join(tr.itertext()) == "Никогда не говори так, x < y и 2 < 3."
    serialized = etree.tostring(tr, encoding=str)
    assert "<i>Никогда</i>" in serialized
    assert "<i>так</i>" in serialized
    assert "&lt;i&gt;" not in serialized
    assert "x &lt; y" in serialized


def test_render_unit_preserves_newlines_with_italics() -> None:
    block = _block("Line one\nLine two\nLine three", block_type=BlockType.POEM)
    root = _render_chapter(
        (block,),
        {
            block.id: (
                _unit(
                    block,
                    translation="<i>Первая строка</i>\nОбычная строка\n<i>Третья строка</i>",
                    lines=True,
                ),
            )
        },
    )
    tr, = _translation_paragraphs(root)
    assert [_local(child) for child in tr] == ["i", "br", "br", "i"]
    assert [el.text for el in _elements(tr, "i")] == ["Первая строка", "Третья строка"]
    assert tr[1].tail == "Обычная строка"


@pytest.mark.parametrize(
    ("translation", "expected_tags", "expected_italics", "expected_plain"),
    [
        (
            "<i>Слово[^1] дальше</i>",
            ["i", "a", "i"],
            ["Слово", " дальше"],
            "Слово1 дальше",
        ),
        (
            "<i>Слово [^1] дальше</i>",
            ["i", "a", "i"],
            ["Слово ", " дальше"],
            "Слово 1 дальше",
        ),
        (
            "<i>[^1] дальше</i>",
            ["a", "i"],
            [" дальше"],
            "1 дальше",
        ),
        (
            "<i>Слово[^1]</i>",
            ["i", "a"],
            ["Слово"],
            "Слово1",
        ),
    ],
)
def test_render_unit_footnote_marker_inside_italics_uses_flat_dom_model(
    translation: str,
    expected_tags: list[str],
    expected_italics: list[str],
    expected_plain: str,
) -> None:
    text = "Word1 next"
    ref = InlineAnnotation(
        type=InlineAnnotationType.FOOTNOTE_REFERENCE,
        start=4,
        end=5,
        target="chapter.xhtml#fn1",
    )
    block = _block(text, annotations=(ref,))
    root = _render_chapter(
        (block,),
        {block.id: (_unit(block, translation=translation),)},
    )
    tr, = _translation_paragraphs(root)
    assert [_local(child) for child in tr] == expected_tags
    italics = _elements(tr, "i")
    assert [el.text for el in italics] == expected_italics
    links = _elements(tr, "a")
    assert len(links) == 1
    assert links[0].getparent() is tr
    assert links[0].get("href") == "#fn1"
    assert links[0].get(_EPUB_TYPE) == "noteref"
    assert links[0].text == "1"
    assert "".join(tr.itertext()) == expected_plain


def test_render_verse_stanza_renders_italics_newlines_footnotes_and_chunking() -> None:
    # 12-line stanza forces chunking from Stage 1 and includes `\n` and `[^1]` inside `<i>…</i>`.
    blocks: list[DocumentBlock] = []
    units: dict[str, tuple[LayoutUnit, ...]] = {}
    for idx in range(12):
        if idx == 1:
            ref = InlineAnnotation(
                type=InlineAnnotationType.FOOTNOTE_REFERENCE,
                start=10,
                end=11,
                target="chapter.xhtml#fn1",
            )
            b = _block(
                f"Verse line1 {idx + 1},",
                block_id=f"v-{idx}",
                block_type=BlockType.POEM,
                order=idx,
                annotations=(ref,),
            )
            tr = "<i>Строка[^1] вторая,</i>"
        elif idx == 2:
            b = _block(
                f"Verse line {idx + 1}\nsubline,",
                block_id=f"v-{idx}",
                block_type=BlockType.POEM,
                order=idx,
            )
            tr = "<i>Третья</i>\n<i>подстрока,</i>"
        else:
            ending = "." if (idx + 1) % 4 == 0 else ","
            b = _block(
                f"Verse line {idx + 1}{ending}",
                block_id=f"v-{idx}",
                block_type=BlockType.POEM,
                order=idx,
            )
            tr = f"<i>Строка {idx + 1}{ending}</i>"
        blocks.append(b)
        units[b.id] = (_unit(b, translation=tr, lines=True),)

    root = _render_chapter(tuple(blocks), units)
    trs = _translation_paragraphs(root)
    assert len(trs) >= 2  # chunked multi-block verse stanza
    serialized_all = "".join(etree.tostring(tr, encoding=str) for tr in trs)
    assert "&lt;i&gt;" not in serialized_all
    assert "<i>Строка</i>" in serialized_all
    assert "<i> вторая,</i>" in serialized_all
    assert "<i>Третья</i>" in serialized_all
    assert "<i>подстрока,</i>" in serialized_all
    # Footnote link in chunk 0 is direct child of <p class="lg-tr">, not inside <i>.
    first_tr = trs[0]
    links = _elements(first_tr, "a")
    assert len(links) == 1
    assert links[0].getparent() is first_tr
    assert links[0].text == "1"
    assert len(_elements(first_tr, "br")) >= 1


@pytest.mark.parametrize(
    ("bad_translation", "expected_escaped_fragment"),
    [
        ("<script>alert(1)</script>", "&lt;script&gt;alert(1)&lt;/script&gt;"),
        ('<i onclick="alert(1)">x</i>', "&lt;i onclick="),
        ("<b>жирный</b>", "&lt;b&gt;жирный&lt;/b&gt;"),
        ("<i>незакрытый курсив", "незакрытый курсив"),
        ("лишний</i> курсив", "лишний курсив"),
        ("<i>вложенный <i>курсив</i></i>", "вложенный курсив"),
        ("<i>перенос\nвнутри</i>", "<br/>"),
        ("<i>Никогда</i> и <script>x</script>", "&lt;script&gt;x&lt;/script&gt;"),
    ],
)
def test_render_unit_and_verse_fail_closed_on_foreign_html_and_unbalanced_italics(
    bad_translation: str,
    expected_escaped_fragment: str,
) -> None:
    # 1) Single unit via render_unit
    block = _block("Sample source text.")
    root = _render_chapter((block,), {block.id: (_unit(block, translation=bad_translation),)})
    tr, = _translation_paragraphs(root)
    assert _elements(tr, "i") == []
    assert _elements(tr, "script") == []
    assert _elements(tr, "b") == []
    serialized = etree.tostring(tr, encoding=str)
    assert expected_escaped_fragment in serialized
    assert "<script>" not in serialized
    assert "<b>" not in serialized
    assert "<i " not in serialized

    # 2) Multi-block verse stanza via render_verse_stanza
    b1 = _block("First line,", block_id="p1", block_type=BlockType.POEM, order=0)
    b2 = _block("Second line.", block_id="p2", block_type=BlockType.POEM, order=1)
    stanza_root = _render_chapter(
        (b1, b2),
        {
            b1.id: (_unit(b1, translation=bad_translation, lines=True),),
            b2.id: (_unit(b2, translation="<i>Валидная строка.</i>", lines=True),),
        },
    )
    stanza_tr, = _translation_paragraphs(stanza_root)
    assert _elements(stanza_tr, "script") == []
    assert _elements(stanza_tr, "b") == []
    # Only the valid second line gets an <i> node; the broken first line fails closed.
    assert [el.text for el in _elements(stanza_tr, "i")] == ["Валидная строка."]
    stanza_serialized = etree.tostring(stanza_tr, encoding=str)
    assert expected_escaped_fragment in stanza_serialized
    assert "<script>" not in stanza_serialized


def test_render_unit_fail_closed_preserves_footnote_link_without_italics() -> None:
    ref = InlineAnnotation(
        type=InlineAnnotationType.FOOTNOTE_REFERENCE,
        start=4,
        end=5,
        target="chapter.xhtml#fn1",
    )
    block = _block("Word1 next", annotations=(ref,))
    root = _render_chapter(
        (block,),
        {block.id: (_unit(block, translation="<i>Слово[^1] без закрытия"),)},
    )
    tr, = _translation_paragraphs(root)
    assert _elements(tr, "i") == []
    links = _elements(tr, "a")
    assert len(links) == 1
    assert links[0].text == "1"
    assert "".join(tr.itertext()) == "Слово1 без закрытия"


def test_is_long_unit_and_stanza_volume_ignore_inline_italic_tag_overhead() -> None:
    source_text = "a" * 200
    block = _block(source_text)
    plain_tr = "б" * (_LONG_UNIT_CHAR_LIMIT - len(source_text))  # total visual volume == 450
    italic_tr = "".join(f"<i>{plain_tr[i : i + 50]}</i>" for i in range(0, len(plain_tr), 50))
    assert len(italic_tr) > len(plain_tr) + 20  # raw length would cross 450

    plain_unit = _unit(block, translation=plain_tr)
    italic_unit = _unit(block, translation=italic_tr)
    over_unit = _unit(block, translation=plain_tr + "я")

    assert _is_long_unit(block, plain_unit) is False
    assert _is_long_unit(block, italic_unit) is False
    assert _is_long_unit(block, over_unit) is True

    # Verify rendered class does not flip to lg-unit-long due to <i>…</i> tags.
    root = _render_chapter((block,), {block.id: (italic_unit,)})
    unit_div = next(node for node in _elements(root, "div") if "lg-unit" in _classes(node))
    assert "lg-unit-long" not in _classes(unit_div)

    # Verify stanza visual volume ignores <i>…</i> tags too.
    assert _stanza_visual_volume(((block, italic_unit),)) == _stanza_visual_volume(
        ((block, plain_unit),)
    )


def test_exported_epub_with_italics_and_footnote_inside_italics_passes_epubcheck(
    tmp_path: Path,
) -> None:
    heading = _block(
        "Chapter 1",
        block_id="h1",
        block_type=BlockType.HEADING,
        order=0,
    )
    fn_ref = InlineAnnotation(
        type=InlineAnnotationType.FOOTNOTE_REFERENCE,
        start=4,
        end=5,
        target="ch1.xhtml#fn1",
    )
    italic_span = InlineAnnotation(
        type=InlineAnnotationType.ITALIC,
        start=0,
        end=10,
    )
    target_p = replace(
        _block(
            "Word1 next and plain.",
            block_id="p1",
            order=1,
            annotations=(italic_span, fn_ref),
        ),
        source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/*[2]"),
    )
    v1 = replace(
        _block("First verse line,", block_id="v1", block_type=BlockType.POEM, order=2),
        source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/*[3]"),
    )
    v2 = replace(
        _block("Second verse line.", block_id="v2", block_type=BlockType.POEM, order=3),
        source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/*[4]"),
    )
    fn_aside = DocumentBlock(
        id="fn1",
        section_id="sec-1",
        type=BlockType.FOOTNOTE,
        order=4,
        text="",
        source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/*[5]"),
        attributes={"anchor_ids": "fn1"},
    )
    fn_body = DocumentBlock(
        id="fn1-p",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=5,
        text="A short footnote.",
        source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/*[5]/p[1]"),
        parent_id="fn1",
    )

    book_uuid = "11111111-1111-4111-8111-111111111111"
    section = DocumentSection(
        id="sec-1",
        document_id=book_uuid,
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(heading, target_p, v1, v2, fn_aside, fn_body),
    )
    document = CanonicalDocument(
        id=book_uuid,
        metadata=BookMetadata(title="Italics Footnote Test", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )

    units: dict[str, tuple[LayoutUnit, ...]] = {
        heading.id: (_unit(heading),),
        target_p.id: (_unit(target_p, translation="<i>Слово[^1] дальше</i> и обычно."),),
        v1.id: (_unit(v1, translation="<i>Первая строка,</i>", lines=True),),
        v2.id: (_unit(v2, translation="<i>Вторая строка.</i>", lines=True),),
    }
    results = {
        target_p.id: BlockProcessingResult(
            block_id=target_p.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="<i>Слово[^1] дальше</i> и обычно.",
        ),
        v1.id: BlockProcessingResult(
            block_id=v1.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="<i>Первая строка,</i>",
        ),
        v2.id: BlockProcessingResult(
            block_id=v2.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="<i>Вторая строка.</i>",
        ),
    }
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
            has_notes=False,
            labels=frozenset(),
            has_ipa=False,
            has_poems=True,
            has_speakers=False,
            sections=frozenset(),
        ),
    )

    out_epub = tmp_path / "italics_fn_out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(out_epub),
            block_results=results,
            layout=layout,
        )
    )
    assert verify_exported_epub(str(out_epub)) == ()

    with ZipFile(out_epub) as archive:
        chapter_name = next(n for n in archive.namelist() if "ch1" in n and n.endswith(".xhtml"))
        chapter_root = etree.fromstring(archive.read(chapter_name))
    tr_ps = _translation_paragraphs(chapter_root)
    assert len(tr_ps) == 2
    assert [_local(child) for child in tr_ps[0]] == ["i", "a", "i"]
    assert [el.text for el in _elements(tr_ps[0], "i")] == ["Слово", " дальше"]
    assert tr_ps[0][-1].tail == " и обычно."

    epubcheck = shutil.which("epubcheck") or (
        "/opt/homebrew/bin/epubcheck"
        if Path("/opt/homebrew/bin/epubcheck").is_file()
        else None
    )
    if epubcheck is None:
        pytest.skip("epubcheck not installed")

    report_path = tmp_path / "epubcheck.json"
    proc = subprocess.run(
        [epubcheck, "--usage", "--json", str(report_path), str(out_epub)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert report_path.is_file(), f"epubcheck produced no report: {proc.stderr}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checker = report.get("checker", {})
    assert checker.get("nFatal", 0) == 0, report.get("messages")
    assert checker.get("nError", 0) == 0, report.get("messages")
    assert checker.get("nWarning", 0) == 0, report.get("messages")
    assert checker.get("nUsage", 0) == 0, report.get("messages")
