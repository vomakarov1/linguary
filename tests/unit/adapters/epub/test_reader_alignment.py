"""Unit tests for preserving centered alignment metadata in `EbookLibEpubReader`."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.reader import (
    EbookLibEpubReader,
    _BlockContext,
    _is_centered,
    _SectionBuilder,
)
from linguary.application.ports.epub import EpubReadRequest
from linguary.domain import BlockType

_CONTAINER_XML = """<?xml version="1.0" encoding="UTF-8"?>
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

_OPF_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">book-align-test</dc:identifier>
    <dc:title>Alignment Test</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="ch1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>
"""


def _write_single_chapter_epub(tmp_path: Path, body_html: str) -> Path:
    epub_path = tmp_path / "sample.epub"
    xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        "<head><title>Chapter 1</title></head>\n"
        f"<body>{body_html}</body>\n"
        "</html>\n"
    )
    with zipfile.ZipFile(epub_path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", _CONTAINER_XML)
        archive.writestr("OEBPS/content.opf", _OPF_TEMPLATE)
        archive.writestr("OEBPS/chapter1.xhtml", xhtml)
    return epub_path


def _read_blocks(tmp_path: Path, body_html: str):
    epub_path = _write_single_chapter_epub(tmp_path, body_html)
    imported = EbookLibEpubReader().read(
        EpubReadRequest(
            book_id="align-book",
            source_path=str(epub_path),
            target_language="ru",
        )
    )
    assert len(imported.document.sections) == 1
    return imported.document.sections[0].blocks


@pytest.mark.parametrize(
    ("body_html", "expected_text"),
    [
        ('<p class="center">Title</p>', "Title"),
        ('<p class="centred">Centred</p>', "Centred"),
        ('<p class="centered">Centered</p>', "Centered"),
        ('<p class="Center">Mixed Case</p>', "Mixed Case"),
        ('<div class="dedication"><p>For Jessica</p></div>', "For Jessica"),
        ('<div class="titlepage"><p>First Edition</p></div>', "First Edition"),
        ('<div class="halftitle"><p>Half Title</p></div>', "Half Title"),
        ('<p style="text-align: center">Subtitle</p>', "Subtitle"),
        ('<p style="margin: 0; TEXT-ALIGN:center;">Styled</p>', "Styled"),
        ('<p style="text-align: center !important">Important</p>', "Important"),
        ('<div style="text-align: center"><p>Inherited style</p></div>', "Inherited style"),
        ('<div class="center">Direct leaf text</div>', "Direct leaf text"),
    ],
)
def test_epub_import_preserves_center_alignment(
    tmp_path: Path, body_html: str, expected_text: str
) -> None:
    blocks = _read_blocks(tmp_path, body_html)
    assert len(blocks) == 1
    assert blocks[0].text == expected_text
    assert blocks[0].attributes.get("align") == "center"


def test_flush_run_preserves_container_center_alignment(tmp_path: Path) -> None:
    blocks = _read_blocks(
        tmp_path,
        '<div class="center">Direct text<p>Inner paragraph</p></div>',
    )
    assert [block.text for block in blocks] == ["Direct text", "Inner paragraph"]
    assert blocks[0].source_reference.structural_path.endswith("/text()[1]")
    assert blocks[0].attributes.get("align") == "center"
    assert blocks[1].attributes.get("align") == "center"


def test_title_class_centers_heading_only_not_prose(tmp_path: Path) -> None:
    blocks = _read_blocks(
        tmp_path,
        '<div class="title"><p>Copyright 1997</p></div>'
        '<h1 class="title">Book Title</h1>'
        '<div class="title"><h2>Subtitle Heading</h2></div>'
        '<div class="title">Direct prose<p>More prose</p></div>',
    )
    by_text = {block.text: block for block in blocks}

    assert by_text["Copyright 1997"].type is BlockType.PARAGRAPH
    assert "align" not in by_text["Copyright 1997"].attributes

    assert by_text["Direct prose"].type is BlockType.PARAGRAPH
    assert "align" not in by_text["Direct prose"].attributes

    assert by_text["More prose"].type is BlockType.PARAGRAPH
    assert "align" not in by_text["More prose"].attributes

    assert by_text["Book Title"].type is BlockType.HEADING
    assert by_text["Book Title"].attributes.get("align") == "center"

    assert by_text["Subtitle Heading"].type is BlockType.HEADING
    assert by_text["Subtitle Heading"].attributes.get("align") == "center"


def test_plain_prose_and_non_center_styles_have_no_align_attribute(tmp_path: Path) -> None:
    blocks = _read_blocks(
        tmp_path,
        "<p>Prose</p>"
        '<p class="body-center">Not an exact token</p>'
        '<p style="text-align: left">Left prose</p>'
        '<div class="dedication"><p style="text-align: left">Override left</p></div>',
    )
    assert len(blocks) == 4
    for block in blocks:
        assert "align" not in block.attributes


def test_section_builder_direct_flush_run_in_centered_div() -> None:
    html = etree.fromstring(
        '<html><body><div class="center">Direct run<hr/></div></body></html>'
    )
    body = html.find("body")
    assert body is not None
    builder = _SectionBuilder(
        book_id="book",
        section_id="sec",
        resource_path="ch1.xhtml",
        footnote_ids=frozenset(),
        manifest_paths=frozenset({"ch1.xhtml"}),
    )
    builder.walk(body, _BlockContext())
    text_blocks = [block for block in builder.blocks if block.text == "Direct run"]
    assert len(text_blocks) == 1
    assert text_blocks[0].attributes.get("align") == "center"


def test_is_centered_handles_detached_element_and_missing_container() -> None:
    detached = etree.fromstring("<p>Detached</p>")
    assert _is_centered(detached, container=None, block_type=BlockType.PARAGRAPH) is False
    assert _is_centered(None, container=None, block_type=BlockType.PARAGRAPH) is False


def test_multiple_text_align_declarations_use_last_value(tmp_path: Path) -> None:
    """Adjacent `text-align` rules in one `style` attribute honor the last declaration."""
    blocks = _read_blocks(
        tmp_path,
        '<p style="text-align: center; text-align: left">Override to left</p>'
        '<p style="text-align: left; text-align: center">Override to center</p>'
        '<p style="text-align: left;text-align:center;">Compact override to center</p>'
        '<p style="text-align: center !important; text-align: right">Override to right</p>',
    )
    by_text = {block.text: block for block in blocks}

    assert "align" not in by_text["Override to left"].attributes
    assert by_text["Override to center"].attributes.get("align") == "center"
    assert by_text["Compact override to center"].attributes.get("align") == "center"
    assert "align" not in by_text["Override to right"].attributes


