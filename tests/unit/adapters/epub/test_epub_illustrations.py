"""Unit tests for `linguary.adapters.epub.illustrations` (MR E1a)."""

from __future__ import annotations

import ast
import io
import json
import os
import random
import shutil
import stat
import struct
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import pytest
from PIL import Image

from linguary.adapters.epub import verify_exported_epub
from linguary.adapters.epub.illustrations import (
    MAX_ILLUSTRATION_BYTES,
    OPF_NS,
    XHTML_NS,
    XML_NS,
    EpubIllustrationEmbedderAdapter,
    _parse_xml,
    _resolve_href_to_zip_path,
    detect_image_format,
    embed_illustrations_into_epub,
)
from linguary.adapters.epub.images import ZIP_ENTRY_EXTERNAL_ATTR, is_stored_media_path
from linguary.application.ports.epub import (
    EmbedIllustrationsRequest,
    EpubIllustrationEmbedError,
    IllustrationBlockMapping,
    IllustrationSectionMapping,
)

ADAPTER_PATH = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "linguary"
    / "adapters"
    / "epub"
    / "illustrations.py"
)

# Minimal valid 1x1 PNG (67 bytes)
PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)

# Minimal valid 1x1 JPEG (160 bytes)
JPEG_1X1 = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000"
    "ffdb004300080606070605080707070909080a0c"
    "140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20"
    "242e2720222c231c1c2837292c30313434341f27"
    "393d38323c2e333432ffc0000b08000100010101"
    "1100ffc400140001000000000000000000000000"
    "00000009ffc40014100100000000000000000000"
    "000000000000ffda0008010100003f00d2cf20ffd9"
)

# Minimal valid 1x1 lossless WebP (RIFF/WEBP VP8L)
WEBP_1X1 = (
    b"RIFF\x1a\x00\x00\x00WEBPVP8L\r\x00\x00\x00/\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00"
)


def _write_epub_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        mime_info = zipfile.ZipInfo("mimetype")
        mime_info.compress_type = zipfile.ZIP_STORED
        zf.writestr(mime_info, b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)


def _assert_epub_valid(epub_path: Path, tmp_path: Path) -> None:
    assert verify_exported_epub(epub_path) == ()
    epubcheck_bin = shutil.which("epubcheck")
    if not epubcheck_bin:
        return
    report_path = tmp_path / f"{epub_path.stem}-epubcheck.json"
    proc = subprocess.run(
        [epubcheck_bin, str(epub_path), "--json", str(report_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert report_path.is_file(), f"epubcheck produced no JSON report:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    checker = payload.get("checker", {})
    messages = payload.get("messages", [])
    fatals = int(checker.get("nFatal", 0) or 0)
    errors = int(checker.get("nError", 0) or 0)
    warnings = int(checker.get("nWarning", 0) or 0)
    assert proc.returncode == 0 and fatals == 0 and errors == 0 and warnings == 0, (
        f"epubcheck reported fatals={fatals}, errors={errors}, warnings={warnings}:\n"
        f"{json.dumps(messages, ensure_ascii=False, indent=2)}"
    )


def _assert_zip_packaging_invariants(epub_path: Path) -> None:
    assert stat.S_IMODE(epub_path.stat().st_mode) == 0o644
    with zipfile.ZipFile(epub_path, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert infos[0].external_attr == ZIP_ENTRY_EXTERNAL_ATTR
        assert zf.read("mimetype") == b"application/epub+zip"
        for info in infos[1:]:
            assert info.external_attr == ZIP_ENTRY_EXTERNAL_ATTR
            expected_compress = (
                zipfile.ZIP_STORED if is_stored_media_path(info.filename) else zipfile.ZIP_DEFLATED
            )
            assert info.compress_type == expected_compress, (
                f"Unexpected compression for {info.filename}: {info.compress_type}"
            )


def _create_minimal_epub3_and_sections(
    epub_path: Path,
    *,
    opf_dir: str = "OEBPS",
    chapter_href: str = "Text/ch1.xhtml",
    section_resource_path: str | None = None,
    chapter_body_xhtml: str | None = None,
    blocks: list[tuple[str, str, int, str]] | None = None,
    extra_manifest_items: str = "",
    extra_files: dict[str, bytes] | None = None,
    initial_css: str = "body { font-family: serif; }\n",
) -> dict[str, IllustrationSectionMapping]:
    """Create a valid EPUB 3 archive and a matching pure `sections` mapping (no SQLite)."""
    opf_zip_path = f"{opf_dir}/content.opf" if opf_dir else "content.opf"
    chapter_zip_path = f"{opf_dir}/{chapter_href}" if opf_dir else chapter_href
    nav_zip_path = f"{opf_dir}/nav.xhtml" if opf_dir else "nav.xhtml"
    css_zip_path = f"{opf_dir}/linguary.css" if opf_dir else "linguary.css"
    css_rel_from_chapter = "../linguary.css" if "/" in chapter_href else "linguary.css"

    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
        "<rootfiles>"
        f'<rootfile full-path="{opf_zip_path}" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>\n"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'version="3.0" unique-identifier="pub-id">\n'
        "  <metadata>\n"
        '    <dc:identifier id="pub-id">urn:uuid:11111111-2222-3333-4444-555555555555</dc:identifier>\n'
        "    <dc:title>Test Adapted Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "    <dc:language>ru</dc:language>\n"
        '    <meta property="dcterms:modified">2026-12-27T12:00:00Z</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        f'    <item id="ch1" href="{chapter_href}" media-type="application/xhtml+xml"/>\n'
        f"{extra_manifest_items}"
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="ch1"/>\n'
        "  </spine>\n"
        "</package>\n"
    )
    nav_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
        'lang="en" xml:lang="en">\n'
        '<head><meta charset="utf-8"/><title>Contents</title></head>\n'
        '<body><nav epub:type="toc" id="toc"><h1>Contents</h1><ol>'
        f'<li><a href="{chapter_href}">Chapter 1</a></li>'
        "</ol></nav></body></html>\n"
    )
    if chapter_body_xhtml is None:
        chapter_body_xhtml = (
            '<section epub:type="chapter" id="sec_ch1">'
            '<div class="lg-unit lg-end"><h1 lang="en" xml:lang="en">Chapter One</h1></div>'
            '<div class="lg-unit lg-end">'
            '<p lang="en" xml:lang="en" class="lg-src">First paragraph text.</p>'
            '<p lang="ru" xml:lang="ru" class="lg-tr">Первый абзац.</p>'
            "</div>"
            '<div class="lg-unit lg-end">'
            '<p lang="en" xml:lang="en" class="lg-src">'
            'Second paragraph<a class="lg-ref" href="#ln-ch01-001" epub:type="noteref"><sup>1</sup></a> text.'
            "</p>"
            '<p lang="ru" xml:lang="ru" class="lg-tr">Второй абзац.</p>'
            '<ol class="lg-notes" lang="ru" xml:lang="ru">'
            '<li id="ln-ch01-001" epub:type="footnote"><span class="lg-num">1</span> '
            '<span class="lg-term" lang="en" xml:lang="en">paragraph</span> — '
            '<span class="lg-note-body">абзац</span></li>'
            "</ol>"
            "</div>"
            '<div class="lg-unit lg-end">'
            '<p lang="en" xml:lang="en" class="lg-src">Third paragraph text.</p>'
            '<p lang="ru" xml:lang="ru" class="lg-tr">Третий абзац.</p>'
            "</div>"
            "</section>"
        )
    chapter_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
        'lang="en" xml:lang="en">\n'
        "<head>"
        '<meta charset="utf-8"/>'
        "<title>Chapter 1</title>"
        f'<link rel="stylesheet" type="text/css" href="{css_rel_from_chapter}"/>'
        "</head>\n"
        f"<body>{chapter_body_xhtml}</body>\n"
        "</html>\n"
    )
    files: dict[str, bytes] = {
        "META-INF/container.xml": container_xml.encode("utf-8"),
        opf_zip_path: opf_xml.encode("utf-8"),
        nav_zip_path: nav_xhtml.encode("utf-8"),
        css_zip_path: initial_css.encode("utf-8"),
        chapter_zip_path: chapter_xhtml.encode("utf-8"),
    }
    if extra_files:
        files.update(extra_files)
    _write_epub_zip(epub_path, files)

    if blocks is None:
        blocks = [
            ("blk-pb", "PageBreak", 0, ""),
            ("blk-h1", "Heading", 1, "Chapter One"),
            ("blk-1", "Paragraph", 2, "First paragraph text."),
            ("blk-2", "Paragraph", 3, "Second paragraph text."),
            ("blk-3", "Paragraph", 4, "Third paragraph text."),
        ]
    return {
        "sec-1": IllustrationSectionMapping(
            section_id="sec-1",
            source_resource_path=section_resource_path or chapter_href,
            blocks=tuple(
                IllustrationBlockMapping(id=bid, type=btype, order=border, text=btext)
                for bid, btype, border, btext in blocks
            ),
        )
    }


def _parse_jpeg_sof(data: bytes) -> tuple[int, int, int, int] | None:
    """Return `(marker, width, height, num_components)` from the JPEG SOF segment."""
    if not data.startswith(b"\xff\xd8\xff"):
        return None
    idx = 2
    total = len(data)
    while idx < total - 1:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < total and data[idx] == 0xFF:
            idx += 1
        if idx >= total:
            break
        marker = data[idx]
        idx += 1
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xDA or idx + 2 > total:
            break
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > total:
            break
        if marker in {0xC0, 0xC1, 0xC2}:
            _prec, height, width, nf = struct.unpack(">BHHB", data[idx + 2 : idx + 8])
            return marker, width, height, nf
        idx += seg_len
    return None


def _make_realistic_1024_png(seed: int, *, color: bool = False) -> bytes:
    """Generate a deterministic 1024x1024 RGB book-illustration PNG."""
    w, h = 1024, 1024
    rng = random.Random(seed)
    grid = 16
    cell = w // grid
    coarse = [[rng.randint(70, 235) for _ in range(grid + 1)] for _ in range(grid + 1)]
    raw = bytearray((w * 3 + 1) * h)
    pos = 0
    for y in range(h):
        raw[pos] = 0
        pos += 1
        gy, fy = divmod(y, cell)
        wy = fy / cell
        r0, r1 = coarse[gy], coarse[gy + 1]
        for gx in range(grid):
            v00 = r0[gx] * (1.0 - wy) + r1[gx] * wy
            v01 = r0[gx + 1] * (1.0 - wy) + r1[gx + 1] * wy
            step = (v01 - v00) / cell
            val = v00
            x_base = gx * cell
            for dx in range(cell):
                x = x_base + dx
                iv = int(val) + ((x * 31 ^ y * 17 ^ seed) & 3)
                if 120 <= iv <= 125:
                    iv -= 40
                iv = max(15, min(248, iv))
                if color:
                    raw[pos] = min(255, iv + (x >> 5))
                    raw[pos + 1] = iv
                    raw[pos + 2] = max(0, iv - (y >> 5) + 12)
                else:
                    raw[pos] = min(255, iv + 4)
                    raw[pos + 1] = iv
                    raw[pos + 2] = max(0, iv - 6)
                pos += 3
                val += step

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        body = ctype + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _chunk(b"IEND", b"")
    )


def _make_decompression_bomb_png(width: int = 20_000, height: int = 20_000) -> bytes:
    def _chunk(chunk_type: bytes, payload: bytes) -> bytes:
        body = chunk_type + payload
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")


def _make_exif_rotated_jpeg(width: int = 400, height: int = 200, orientation: int = 6) -> bytes:
    img = Image.new("RGB", (width, height), (30, 60, 200))
    exif = img.getexif()
    exif[274] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, exif=exif)
    return buf.getvalue()


def test_illustrations_adapter_has_no_sqlite3_or_subprocess_imports() -> None:
    tree = ast.parse(ADAPTER_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
    assert "sqlite3" not in imported_roots
    assert "subprocess" not in imported_roots


def test_embed_illustrations_inserts_figure_dimensions_manifest_css_0644_zip_stored_and_epubcheck(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "book.epub"
    epub_out = tmp_path / "book-ill.epub"
    img_path = tmp_path / "m1.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "illustrations_manifest.json"

    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": "book-1",
                "generation_id": "gen-1",
                "moments": [
                    {
                        "moment_id": "m1",
                        "section_id": "sec-1",
                        "title_ru": "Сова на фонарном столбе",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img_path),
                        "media_type": "image/png",
                        "filename": "m1.png",
                    }
                ],
                "failed_moments": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    prev_umask = os.umask(0o077)
    try:
        summary = embed_illustrations_into_epub(
            epub_path=epub_in,
            sections=sections,
            manifest_path=manifest_path,
            output_path=epub_out,
        )
    finally:
        os.umask(prev_umask)

    assert summary["images_embedded"] == 1
    assert summary["failed_embeds"] == []
    assert summary["css_updated"] is True
    assert summary["embedded"][0]["match_strategy"] == "exact"
    assert summary["embedded"][0]["width"] == 1
    assert summary["embedded"][0]["height"] == 1

    _assert_zip_packaging_invariants(epub_out)

    with zipfile.ZipFile(epub_out, "r") as zf:
        assert "OEBPS/images/m1.png" in zf.namelist()
        assert zf.read("OEBPS/images/m1.png") == PNG_1X1

        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert "ns0:" not in ch_xml
        assert "ns1:" not in ch_xml
        assert '<figure class="lg-illustration">' in ch_xml
        assert 'src="../images/m1.png"' in ch_xml
        assert 'alt="Сова на фонарном столбе"' in ch_xml
        assert 'width="1"' in ch_xml
        assert 'height="1"' in ch_xml
        assert "<figcaption" not in ch_xml
        assert (
            ch_xml.index("Second paragraph")
            < ch_xml.index('<figure class="lg-illustration">')
            < ch_xml.index("Third paragraph text.")
        )

        opf = zf.read("OEBPS/content.opf").decode("utf-8")
        assert "ns0:" not in opf
        assert "ns1:" not in opf
        assert 'id="lg-ill-m1"' in opf
        assert 'href="images/m1.png"' in opf
        assert 'media-type="image/png"' in opf

        css = zf.read("OEBPS/linguary.css").decode("utf-8")
        assert ".lg-illustration {" in css
        assert ".lg-illustration img {" in css
        assert "figcaption" not in css

    _assert_epub_valid(epub_out, tmp_path)


def test_embed_illustrations_split_multi_unit_block_inserts_after_last_lg_cont(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "split.epub"
    epub_out = tmp_path / "split-out.epub"
    img_path = tmp_path / "split.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "manifest.json"

    body = (
        '<section epub:type="chapter" id="sec_ch1">'
        '<div class="lg-unit"><p lang="en" xml:lang="en" class="lg-src">Part one of long block.</p></div>'
        '<div class="lg-unit lg-cont"><p lang="en" xml:lang="en" class="lg-src">Part two of long block.</p></div>'
        '<div class="lg-unit lg-cont lg-end"><p lang="en" xml:lang="en" class="lg-src">Part three of long block.</p></div>'
        '<div class="lg-unit lg-end"><p lang="en" xml:lang="en" class="lg-src">Next separate paragraph.</p></div>'
        "</section>"
    )
    blocks = [
        ("blk-long", "Paragraph", 0, "Part one of long block. Part two of long block. Part three of long block."),
        ("blk-next", "Paragraph", 1, "Next separate paragraph."),
    ]
    sections = _create_minimal_epub3_and_sections(
        epub_in, chapter_href="ch1.xhtml", chapter_body_xhtml=body, blocks=blocks
    )
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-split",
                        "section_id": "sec-1",
                        "title_ru": "Длинный абзац",
                        "insert_after_block_id": "blk-long",
                        "image_path": str(img_path),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 1
    assert summary["embedded"][0]["match_strategy"] == "exact"

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        assert (
            ch_xml.index("Part three of long block.")
            < ch_xml.index('<figure class="lg-illustration">')
            < ch_xml.index("Next separate paragraph.")
        )
        assert 'src="images/m-split.png"' in ch_xml

    _assert_epub_valid(epub_out, tmp_path)


def test_embed_illustrations_ordinal_fallback_unsorted_blocks_and_section_end_fallback(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "fallback.epub"
    epub_out = tmp_path / "fallback-out.epub"
    img1 = tmp_path / "ord.png"
    img2 = tmp_path / "end.jpg"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(JPEG_1X1)
    manifest_path = tmp_path / "manifest.json"

    body = (
        '<section epub:type="chapter" id="sec_ch1">'
        '<div class="lg-unit lg-end">'
        '<p lang="en" xml:lang="en" class="lg-src">Rendered alpha<sup>1</sup> text.</p>'
        "</div>"
        '<div class="lg-unit lg-end">'
        '<p lang="en" xml:lang="en" class="lg-src">Rendered beta<sup>2</sup> text with extra words.</p>'
        "</div>"
        '<div class="lg-unit lg-end">'
        '<p lang="en" xml:lang="en" class="lg-src">Rendered gamma text.</p>'
        "</div>"
        '<section class="lg-endnotes" epub:type="endnotes"><p>Chapter endnote.</p></section>'
        "</section>"
    )
    # Deliberately pass unsorted block order to verify adapter sorts by `order`
    blocks = [
        ("blk-c", "Paragraph", 2, "Completely different gamma wording in model."),
        ("blk-a", "Paragraph", 0, "Completely different alpha wording in model."),
        ("blk-b", "Paragraph", 1, "Completely different beta wording in model."),
    ]
    sections = _create_minimal_epub3_and_sections(
        epub_in, chapter_href="ch1.xhtml", chapter_body_xhtml=body, blocks=blocks
    )
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-ord",
                        "section_id": "sec-1",
                        "title_ru": "По порядковому индексу",
                        "insert_after_block_id": "blk-b",
                        "image_path": str(img1),
                    },
                    {
                        "moment_id": "m-end",
                        "section_id": "sec-1",
                        "title_ru": "В конец секции",
                        "insert_after_block_id": "nonexistent-block-id",
                        "image_path": str(img2),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 2
    assert summary["embedded"][0]["match_strategy"] == "ordinal"
    assert summary["embedded"][1]["match_strategy"] == "section_end"

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        assert (
            ch_xml.index("Rendered beta")
            < ch_xml.index("По порядковому индексу")
            < ch_xml.index("Rendered gamma")
        )
        assert (
            ch_xml.index("Rendered gamma")
            < ch_xml.index("В конец секции")
            < ch_xml.index("Chapter endnote.")
        )

    _assert_epub_valid(epub_out, tmp_path)


def test_embed_illustrations_multiple_same_block_uuid_ncname_and_collision_safety(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "multi.epub"
    epub_out = tmp_path / "multi-out.epub"
    img1 = tmp_path / "first.png"
    img2 = tmp_path / "second.jpg"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(JPEG_1X1)
    existing_cover = JPEG_1X1[:2] + b"\xff\xfe\x00\x09COVER12" + JPEG_1X1[2:]
    manifest_path = tmp_path / "manifest.json"

    sections = _create_minimal_epub3_and_sections(
        epub_in,
        chapter_href="Text/ch1.xhtml",
        section_resource_path="OEBPS/Text/ch1.xhtml",
        extra_manifest_items=(
            '    <item id="lg-ill-123e4567" href="images/cover.jpg" media-type="image/jpeg"/>\n'
        ),
        extra_files={"OEBPS/images/cover.jpg": existing_cover},
    )
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "123e4567",
                        "section_id": "sec-1",
                        "title_ru": "Первая сцена",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img1),
                        "filename": "cover.png",
                    },
                    {
                        "moment_id": "123e4567",
                        "section_id": "sec-1",
                        "title_ru": "Вторая сцена",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img2),
                        "filename": "cover.jpg",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 2
    assert summary["failed_embeds"] == []

    with zipfile.ZipFile(epub_out, "r") as zf:
        assert zf.read("OEBPS/images/cover.jpg") == existing_cover

        opf_root = ET.fromstring(zf.read("OEBPS/content.opf"))
        manifest_items = [el for el in opf_root.iter() if el.tag == f"{{{OPF_NS}}}item"]
        ids = [el.attrib["id"] for el in manifest_items]
        hrefs = [el.attrib["href"] for el in manifest_items]
        assert len(ids) == len(set(ids))
        assert len(hrefs) == len(set(hrefs))

        ill_ids = [item_id for item_id in ids if item_id.startswith("lg-ill-")]
        assert len(ill_ids) == 3
        for item_id in ill_ids:
            assert item_id[0].isalpha()

        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert (
            ch_xml.index("Second paragraph")
            < ch_xml.index("Первая сцена")
            < ch_xml.index("Вторая сцена")
            < ch_xml.index("Third paragraph text.")
        )

    _assert_epub_valid(epub_out, tmp_path)


def test_embed_illustrations_css_idempotency_in_place_atomic_update_and_noop(
    tmp_path: Path,
) -> None:
    epub_path = tmp_path / "inplace.epub"
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.jpg"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(JPEG_1X1)
    manifest1 = tmp_path / "m1.json"
    manifest2 = tmp_path / "m2.json"
    empty_manifest = tmp_path / "empty.json"

    sections = _create_minimal_epub3_and_sections(epub_path, chapter_href="ch1.xhtml")
    manifest1.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "a",
                        "section_id": "sec-1",
                        "title_ru": "Иллюстрация А",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(img1),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manifest2.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "b",
                        "section_id": "sec-1",
                        "title_ru": "Иллюстрация Б",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img2),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    empty_manifest.write_text(json.dumps({"schema_version": 1, "moments": []}), encoding="utf-8")

    s1 = embed_illustrations_into_epub(
        epub_path=epub_path, sections=sections, manifest_path=manifest1
    )
    assert s1["images_embedded"] == 1
    assert s1["css_updated"] is True

    s2 = embed_illustrations_into_epub(
        epub_path=epub_path, sections=sections, manifest_path=manifest2
    )
    assert s2["images_embedded"] == 1
    assert s2["css_updated"] is False

    # No-op in-place run preserves file bytes untouched; explicit output path writes clean copy
    before_noop = epub_path.read_bytes()
    s_noop = embed_illustrations_into_epub(
        epub_path=epub_path, sections=sections, manifest_path=empty_manifest
    )
    assert s_noop["images_embedded"] == 0
    assert epub_path.read_bytes() == before_noop

    copied_out = tmp_path / "copied-empty.epub"
    s_copy = embed_illustrations_into_epub(
        epub_path=epub_path,
        sections=sections,
        manifest_path=empty_manifest,
        output_path=copied_out,
    )
    assert s_copy["images_embedded"] == 0
    assert copied_out.is_file()
    _assert_zip_packaging_invariants(copied_out)

    _assert_zip_packaging_invariants(epub_path)
    with zipfile.ZipFile(epub_path, "r") as zf:
        css = zf.read("OEBPS/linguary.css").decode("utf-8")
        assert css.count(".lg-illustration {") == 1
        assert css.count(".lg-illustration img {") == 1
        assert "figcaption" not in css

    assert not list(tmp_path.glob("*.tmp"))
    _assert_epub_valid(epub_path, tmp_path)


def test_detect_image_format_and_failed_embed_isolation(tmp_path: Path) -> None:
    assert detect_image_format(PNG_1X1) == (".png", "image/png")
    assert detect_image_format(JPEG_1X1) == (".jpg", "image/jpeg")
    assert detect_image_format(WEBP_1X1) == (".webp", "image/webp")

    for bad_bytes in (
        b"",
        b"not-an-image",
        b"\x89PNG\r\n",
        b"RIFF\x00\x00\x00\x00WAVE",
        b"<html>nope</html>",
    ):
        with pytest.raises(ValueError):
            detect_image_format(bad_bytes)

    epub_in = tmp_path / "partial.epub"
    epub_out = tmp_path / "partial-out.epub"
    good_img = tmp_path / "good.png"
    bad_img = tmp_path / "corrupt.png"
    good_img.write_bytes(PNG_1X1)
    bad_img.write_bytes(b"definitely not a png")
    manifest_path = tmp_path / "manifest.json"

    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="ch1.xhtml")
    sections["sec-missing-xhtml"] = IllustrationSectionMapping(
        section_id="sec-missing-xhtml",
        source_resource_path="Text/missing.xhtml",
        blocks=(),
    )
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    "not-a-dict",
                    {
                        "moment_id": "bad-magic",
                        "section_id": "sec-1",
                        "title_ru": "Битый файл",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(bad_img),
                    },
                    {
                        "moment_id": "missing-file",
                        "section_id": "sec-1",
                        "title_ru": "Нет файла",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(tmp_path / "missing.png"),
                    },
                    {
                        "moment_id": "unknown-section",
                        "section_id": "sec-does-not-exist",
                        "title_ru": "Неизвестная глава",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(good_img),
                    },
                    {
                        "moment_id": "missing-chapter-xhtml",
                        "section_id": "sec-missing-xhtml",
                        "title_ru": "Нет XHTML",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(good_img),
                    },
                    {
                        "moment_id": "good-one",
                        "section_id": "sec-1",
                        "title_ru": "Хорошая картинка",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(good_img),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 1
    assert summary["embedded"][0]["moment_id"] == "good-one"
    assert {f["moment_id"] for f in summary["failed_embeds"]} == {
        "index-0",
        "bad-magic",
        "missing-file",
        "unknown-section",
        "missing-chapter-xhtml",
    }
    _assert_epub_valid(epub_out, tmp_path)


def test_corrupt_image_and_decompression_bomb_emit_explicit_optimization_warnings(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "corrupt.epub"
    epub_out = tmp_path / "corrupt-out.epub"
    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")

    corrupt_png = tmp_path / "broken_chunk.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"corrupt-payload-bytes" * 4)

    bomb_png = tmp_path / "bomb.png"
    bomb_png.write_bytes(_make_decompression_bomb_png())

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "style": "monochrome_ink",
                "moments": [
                    {
                        "moment_id": "m-broken",
                        "section_id": "sec-1",
                        "title_ru": "Битый PNG",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(corrupt_png),
                    },
                    {
                        "moment_id": "m-bomb",
                        "section_id": "sec-1",
                        "title_ru": "Сверхбольшой заголовок",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(bomb_png),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    callback_warnings: list[str] = []
    summary = embed_illustrations_into_epub(
        epub_path=epub_in,
        sections=sections,
        manifest_path=manifest_path,
        output_path=epub_out,
        warn_fn=callback_warnings.append,
    )
    assert summary["images_embedded"] == 2
    assert summary["failed_embeds"] == []
    assert len(summary["optimization_warnings"]) == 2
    assert callback_warnings == summary["optimization_warnings"]
    assert "m-broken (broken_chunk.png)" in summary["optimization_warnings"][0]
    assert "Pillow error:" in summary["optimization_warnings"][0]
    assert "m-bomb (bomb.png)" in summary["optimization_warnings"][1]
    assert "Pillow error:" in summary["optimization_warnings"][1]
    assert [item["optimization_backend"] for item in summary["embedded"]] == [
        "fallback",
        "fallback",
    ]
    assert all(item["width"] is None and item["height"] is None for item in summary["embedded"])

    with zipfile.ZipFile(epub_out, "r") as zf:
        root = ET.fromstring(zf.read("OEBPS/Text/ch1.xhtml"))
        imgs = [el for el in root.iter() if el.tag == f"{{{XHTML_NS}}}img"]
        assert len(imgs) == 2
        for img in imgs:
            assert "width" not in img.attrib
            assert "height" not in img.attrib


def test_embed_illustrations_xml_escapes_title_ru_and_root_opf(tmp_path: Path) -> None:
    epub_in = tmp_path / "escape.epub"
    epub_out = tmp_path / "escape-out.epub"
    img_path = tmp_path / "esc.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "manifest.json"

    special_title = """«Гарри & Хагрид»: "ключ" <1> & 'письмо'"""
    sections = _create_minimal_epub3_and_sections(epub_in, opf_dir="", chapter_href="ch1.xhtml")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "esc_1",
                        "section_id": "sec-1",
                        "title_ru": special_title,
                        "insert_after_block_id": "blk-1",
                        "image_path": str(img_path),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 1

    with zipfile.ZipFile(epub_out, "r") as zf:
        root = ET.fromstring(zf.read("ch1.xhtml"))
        figures = [el for el in root.iter() if el.tag == f"{{{XHTML_NS}}}figure"]
        assert len(figures) == 1
        img_el = figures[0].find(f"{{{XHTML_NS}}}img")
        cap_el = figures[0].find(f"{{{XHTML_NS}}}figcaption")
        assert img_el is not None
        assert cap_el is None
        assert img_el.attrib["src"] == "images/esc_1.png"
        assert img_el.attrib["alt"] == special_title
        assert img_el.attrib["width"] == "1"
        assert img_el.attrib["height"] == "1"

    _assert_epub_valid(epub_out, tmp_path)


def test_embed_illustrations_rejects_utf16_entity_declarations() -> None:
    xxe_text = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE a [<!ENTITY x "boom">]><a>&x;</a>'
    payloads = [
        xxe_text.encode("utf-16"),
        xxe_text.encode("utf-16-le"),
        xxe_text.encode("utf-16-be"),
        b"\xfe\xff" + xxe_text.encode("utf-16-be"),
        xxe_text.replace("UTF-16", "UTF-8").encode("utf-8-sig"),
        '<?xml version="1.0" encoding="ISO-8859-1"?><!DOCTYPE a [<!ENTITY x "café">]><a>&x;</a>'.encode(
            "latin-1"
        ),
    ]
    for payload in payloads:
        with pytest.raises(ValueError, match="<!ENTITY"):
            _parse_xml(payload)

    valid_utf16 = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>OK</p></body></html>'
    ).encode("utf-16")
    root, doctype = _parse_xml(valid_utf16)
    assert root.tag == f"{{{XHTML_NS}}}html"
    assert doctype == b"<!DOCTYPE html>"


def test_embed_illustrations_rejects_zip_slip_and_unsafe_zip_paths(tmp_path: Path) -> None:
    assert _resolve_href_to_zip_path("OEBPS/Text", "../linguary.css") == "OEBPS/linguary.css"

    for base_dir, bad_href in (
        ("", "../../etc/passwd"),
        ("OEBPS", "../../etc/passwd"),
        ("OEBPS/Text", "../../../etc/passwd"),
        ("OEBPS", "/etc/passwd"),
        ("OEBPS", r"..\linguary.css"),
        ("OEBPS", "%2e%2e/%2e%2e/etc/passwd"),
    ):
        with pytest.raises(ValueError, match="Unsafe"):
            _resolve_href_to_zip_path(base_dir, bad_href)

    epub_base = tmp_path / "base.epub"
    img_path = tmp_path / "ok.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "manifest.json"
    sections = _create_minimal_epub3_and_sections(epub_base, chapter_href="Text/ch1.xhtml")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m1",
                        "section_id": "sec-1",
                        "title_ru": "Тест",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(img_path),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with zipfile.ZipFile(epub_base, "r") as zf:
        base_files = {name: zf.read(name) for name in zf.namelist() if name != "mimetype"}

    out_epub = tmp_path / "should_not_write.epub"

    bad_container = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
        "<rootfiles>"
        '<rootfile full-path="../../OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>\n"
    ).encode("utf-8")
    bad_container_epub = tmp_path / "bad_container.epub"
    _write_epub_zip(bad_container_epub, {**base_files, "META-INF/container.xml": bad_container})
    with pytest.raises(ValueError, match="Unsafe"):
        embed_illustrations_into_epub(
            epub_path=bad_container_epub,
            sections=sections,
            manifest_path=manifest_path,
            output_path=out_epub,
        )
    assert not out_epub.exists()

    traversal_epub = tmp_path / "traversal.epub"
    _write_epub_zip(traversal_epub, {**base_files, "../../evil.txt": b"evil"})
    with pytest.raises(ValueError, match="Unsafe"):
        embed_illustrations_into_epub(
            epub_path=traversal_epub,
            sections=sections,
            manifest_path=manifest_path,
            output_path=out_epub,
        )
    assert not out_epub.exists()

    backslash_epub = tmp_path / "backslash.epub"
    _write_epub_zip(backslash_epub, {**base_files, r"OEBPS\evil.png": PNG_1X1})
    with pytest.raises(ValueError, match="Unsafe"):
        embed_illustrations_into_epub(
            epub_path=backslash_epub,
            sections=sections,
            manifest_path=manifest_path,
            output_path=out_epub,
        )
    assert not out_epub.exists()


def test_embed_illustrations_rejects_outside_root_symlink_tilde_and_oversized_images(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "sec.epub"
    epub_out = tmp_path / "sec-out.epub"
    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")

    manifest_dir = tmp_path / "illustrations"
    outside_dir = tmp_path / "outside"
    manifest_dir.mkdir()
    outside_dir.mkdir()

    outside_img = outside_dir / "secret.png"
    outside_img.write_bytes(PNG_1X1)

    symlink_img = manifest_dir / "escape_link.png"
    symlink_img.symlink_to(outside_img)

    symlink_dir = manifest_dir / "escape_dir"
    symlink_dir.symlink_to(outside_dir)

    oversized_img = manifest_dir / "huge.png"
    with oversized_img.open("wb") as fh:
        fh.write(PNG_1X1)
        fh.truncate(MAX_ILLUSTRATION_BYTES + 1)

    good_img = manifest_dir / "good.png"
    good_img.write_bytes(PNG_1X1)

    manifest_path = manifest_dir / "illustrations_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "outside-path",
                        "section_id": "sec-1",
                        "title_ru": "Вне корня",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(outside_img),
                    },
                    {
                        "moment_id": "relative-escape",
                        "section_id": "sec-1",
                        "title_ru": "Относительный побег",
                        "insert_after_block_id": "blk-1",
                        "image_path": "../outside/secret.png",
                    },
                    {
                        "moment_id": "leaf-symlink",
                        "section_id": "sec-1",
                        "title_ru": "Симлинк-файл",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(symlink_img),
                    },
                    {
                        "moment_id": "dir-symlink",
                        "section_id": "sec-1",
                        "title_ru": "Симлинк-каталог",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(symlink_dir / "secret.png"),
                    },
                    {
                        "moment_id": "tilde-path",
                        "section_id": "sec-1",
                        "title_ru": "Домашний путь",
                        "insert_after_block_id": "blk-1",
                        "image_path": "~/Desktop/secret.png",
                    },
                    {
                        "moment_id": "oversized",
                        "section_id": "sec-1",
                        "title_ru": "Слишком большой файл",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(oversized_img),
                    },
                    {
                        "moment_id": "good",
                        "section_id": "sec-1",
                        "title_ru": "Безопасная картинка",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(good_img),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in,
        sections=sections,
        manifest_path=manifest_path,
        output_path=epub_out,
    )
    assert summary["images_embedded"] == 1
    assert summary["embedded"][0]["moment_id"] == "good"
    failed_by_id = {item["moment_id"]: item["error"] for item in summary["failed_embeds"]}
    assert set(failed_by_id) == {
        "outside-path",
        "relative-escape",
        "leaf-symlink",
        "dir-symlink",
        "tilde-path",
        "oversized",
    }
    assert "allowed root" in failed_by_id["outside-path"]
    assert "allowed root" in failed_by_id["relative-escape"]
    assert "symlink" in failed_by_id["leaf-symlink"].lower()
    assert "allowed root" in failed_by_id["dir-symlink"]
    assert "tilde" in failed_by_id["tilde-path"].lower()
    assert "maximum allowed size" in failed_by_id["oversized"]

    with zipfile.ZipFile(epub_out, "r") as zf:
        img_entries = [n for n in zf.namelist() if n.startswith("OEBPS/images/")]
        assert img_entries == ["OEBPS/images/good.png"]
    _assert_epub_valid(epub_out, tmp_path)


def test_embed_15_realistic_1024_pngs_monochrome_grayscale_compression_and_epubcheck(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "hp15.epub"
    epub_out = tmp_path / "hp15-opt.epub"
    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")

    moments = []
    raw_total = 0
    for idx in range(1, 16):
        png_bytes = _make_realistic_1024_png(seed=100 + idx, color=False)
        raw_total += len(png_bytes)
        img_path = tmp_path / f"ill_{idx:02d}.png"
        img_path.write_bytes(png_bytes)
        moments.append(
            {
                "moment_id": f"m-{idx:02d}",
                "section_id": "sec-1",
                "title_ru": f"Иллюстрация {idx}",
                "insert_after_block_id": "blk-2",
                "image_path": str(img_path),
                "media_type": "image/png",
                "filename": f"ill_{idx:02d}.png",
            }
        )

    manifest_path = tmp_path / "illustrations_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": "book-1",
                "generation_id": "gen-15",
                "style": "monochrome_ink",
                "moments": moments,
                "failed_moments": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in,
        sections=sections,
        manifest_path=manifest_path,
        output_path=epub_out,
    )
    assert summary["images_embedded"] == 15
    assert summary["failed_embeds"] == []
    assert summary["optimization_warnings"] == []
    assert summary["original_image_bytes"] == raw_total
    embedded_total = int(summary["embedded_image_bytes"])
    assert raw_total / embedded_total >= 3.0

    _assert_zip_packaging_invariants(epub_out)
    with zipfile.ZipFile(epub_out, "r") as zf:
        opf = zf.read("OEBPS/content.opf").decode("utf-8")
        ch_root = ET.fromstring(zf.read("OEBPS/Text/ch1.xhtml"))
        imgs = [el for el in ch_root.iter() if el.tag == f"{{{XHTML_NS}}}img"]
        assert len(imgs) == 15
        for idx, img_el in enumerate(imgs, start=1):
            zip_entry = f"OEBPS/images/ill_{idx:02d}.jpg"
            assert zip_entry in zf.namelist()
            assert f'href="images/ill_{idx:02d}.jpg"' in opf
            assert img_el.attrib["src"] == f"../images/ill_{idx:02d}.jpg"
            assert img_el.attrib["width"] == "1000"
            assert img_el.attrib["height"] == "1000"
            sof = _parse_jpeg_sof(zf.read(zip_entry))
            assert sof is not None
            marker, width, height, nf = sof
            assert marker == 0xC2
            assert nf == 1
            assert (width, height) == (1000, 1000)
        assert 'media-type="image/jpeg"' in opf
        assert 'media-type="image/png"' not in opf

    _assert_epub_valid(epub_out, tmp_path)


def test_embed_ink_watercolor_exif_transpose_no_optimize_and_validation(tmp_path: Path) -> None:
    epub_in = tmp_path / "wc.epub"
    epub_out = tmp_path / "wc-opt.epub"
    epub_raw = tmp_path / "wc-raw.epub"
    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")

    wc_png_bytes = _make_realistic_1024_png(seed=777, color=True)
    wc_img = tmp_path / "wc_scene.png"
    wc_img.write_bytes(wc_png_bytes)

    rotated_jpg = tmp_path / "rotated.jpg"
    rotated_jpg.write_bytes(_make_exif_rotated_jpeg(400, 200, orientation=6))

    manifest_path = tmp_path / "illustrations_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "style": "ink_watercolor",
                "moments": [
                    {
                        "moment_id": "wc-1",
                        "section_id": "sec-1",
                        "title_ru": "Акварельный замок",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(wc_img),
                        "filename": "wc_scene.png",
                    },
                    {
                        "moment_id": "wc-exif",
                        "section_id": "sec-1",
                        "title_ru": "Повёрнутый кадр",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(rotated_jpg),
                        "filename": "rotated.jpg",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in,
        sections=sections,
        manifest_path=manifest_path,
        output_path=epub_out,
    )
    assert summary["images_embedded"] == 2
    assert summary["style"] == "ink_watercolor"
    assert summary["embedded"][0]["media_type"] == "image/jpeg"
    assert (summary["embedded"][0]["width"], summary["embedded"][0]["height"]) == (850, 850)
    assert (summary["embedded"][1]["width"], summary["embedded"][1]["height"]) == (200, 400)

    _assert_zip_packaging_invariants(epub_out)
    with zipfile.ZipFile(epub_out, "r") as zf:
        sof = _parse_jpeg_sof(zf.read("OEBPS/images/wc_scene.jpg"))
        assert sof == (0xC2, 850, 850, 3)
        ch_root = ET.fromstring(zf.read("OEBPS/Text/ch1.xhtml"))
        imgs = [el for el in ch_root.iter() if el.tag == f"{{{XHTML_NS}}}img"]
        assert (imgs[0].attrib["width"], imgs[0].attrib["height"]) == ("850", "850")
        assert (imgs[1].attrib["width"], imgs[1].attrib["height"]) == ("200", "400")
    _assert_epub_valid(epub_out, tmp_path)

    # --no-optimize preserves raw PNG bytes while still computing EXIF-aware width/height
    raw_summary = embed_illustrations_into_epub(
        epub_path=epub_in,
        sections=sections,
        manifest_path=manifest_path,
        output_path=epub_raw,
        optimize_images=False,
    )
    assert [e["optimization_backend"] for e in raw_summary["embedded"]] == ["disabled", "disabled"]
    with zipfile.ZipFile(epub_raw, "r") as zf:
        assert zf.read("OEBPS/images/wc_scene.png") == wc_png_bytes
        ch_root = ET.fromstring(zf.read("OEBPS/Text/ch1.xhtml"))
        imgs = [el for el in ch_root.iter() if el.tag == f"{{{XHTML_NS}}}img"]
        assert (imgs[0].attrib["width"], imgs[0].attrib["height"]) == ("1024", "1024")
        assert (imgs[1].attrib["width"], imgs[1].attrib["height"]) == ("200", "400")

    # Input validation
    for bad_kwargs in (
        {"style": "watercolor_typo"},
        {"max_image_bytes": 0},
        {"max_image_bytes": True},
        {"max_image_dimension": 0},
        {"max_image_dimension": False},
        {"jpeg_quality": 0},
        {"jpeg_quality": 101},
        {"jpeg_quality": True},
    ):
        with pytest.raises(ValueError):
            embed_illustrations_into_epub(
                epub_path=epub_in,
                sections=sections,
                manifest_path=manifest_path,
                output_path=epub_out,
                **bad_kwargs,  # type: ignore[arg-type]
            )


def test_embed_illustrations_priority0_data_block_id_and_verse_data_block_ids(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "anchors.epub"
    epub_out = tmp_path / "anchors-out.epub"
    img1 = tmp_path / "split_id.png"
    img2 = tmp_path / "verse_c1.png"
    img3 = tmp_path / "verse_c2.png"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(JPEG_1X1)
    img3.write_bytes(PNG_1X1)

    body = (
        '<section epub:type="chapter" id="sec_ch1">'
        '<div class="lg-unit" data-block-id="blk-split">'
        '<p lang="en" xml:lang="en" class="lg-src">Split chunk one.</p></div>'
        '<div class="lg-unit lg-cont lg-end" data-block-id="blk-split">'
        '<p lang="en" xml:lang="en" class="lg-src">Split chunk two.</p></div>'
        '<div class="lg-unit lg-poem" data-block-ids="blk-v1 blk-v2">'
        '<p lang="en" xml:lang="en" class="lg-src">Verse line 1<br/>Verse line 2</p></div>'
        '<div class="lg-unit lg-poem lg-end" data-block-ids="blk-v3 blk-v4">'
        '<p lang="en" xml:lang="en" class="lg-src">Verse line 3<br/>Verse line 4</p></div>'
        "</section>"
    )
    blocks = [
        ("blk-split", "Paragraph", 0, "Completely different text for split block."),
        ("blk-v1", "Poem", 1, "Unrelated verse text 1"),
        ("blk-v2", "Poem", 2, "Unrelated verse text 2"),
        ("blk-v3", "Poem", 3, "Unrelated verse text 3"),
        ("blk-v4", "Poem", 4, "Unrelated verse text 4"),
    ]
    sections = _create_minimal_epub3_and_sections(
        epub_in, chapter_href="Text/ch1.xhtml", chapter_body_xhtml=body, blocks=blocks
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-split-id",
                        "section_id": "sec-1",
                        "title_ru": "После второго чанка сплита",
                        "insert_after_block_id": "blk-split",
                        "image_path": str(img1),
                    },
                    {
                        "moment_id": "m-verse-1",
                        "section_id": "sec-1",
                        "title_ru": "После первого чанка стиха",
                        "insert_after_block_id": "blk-v2",
                        "image_path": str(img2),
                    },
                    {
                        "moment_id": "m-verse-2",
                        "section_id": "sec-1",
                        "title_ru": "После второго чанка стиха",
                        "insert_after_block_id": "blk-v3",
                        "image_path": str(img3),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 3
    assert [e["match_strategy"] for e in summary["embedded"]] == ["block_id", "block_id", "block_id"]

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert (
            ch_xml.index("Split chunk two.")
            < ch_xml.index("После второго чанка сплита")
            < ch_xml.index("Verse line 1")
            < ch_xml.index("После первого чанка стиха")
            < ch_xml.index("Verse line 3")
            < ch_xml.index("После второго чанка стиха")
        )
    _assert_epub_valid(epub_out, tmp_path)


def test_embed_illustrations_after_outer_quote_and_list_in_manifest_order(
    tmp_path: Path,
) -> None:
    epub_in = tmp_path / "chapter.epub"
    epub_out = tmp_path / "illustrated.epub"
    body = (
        '<section epub:type="chapter" id="sec_ch1">'
        '<blockquote id="quote">'
        '<div class="lg-unit lg-poem lg-poem-stanza" data-block-ids="line-a line-b">'
        '<p class="lg-src">First stanza.</p></div>'
        '<div class="lg-unit lg-poem lg-poem-stanza">'
        '<p class="lg-src">Second stanza.</p></div>'
        '</blockquote><ol id="list"><li><ul><li>'
        '<div class="lg-unit" data-block-id="nested"><p class="lg-src">Nested item.</p></div>'
        "</li></ul></li></ol>"
        '<div class="lg-unit" id="paragraph" data-block-id="plain">'
        '<p class="lg-src">A paragraph.</p></div>'
        '<p id="ending">End of chapter.</p>'
        '<aside class="lg-endnotes" id="notes"><p>Notes.</p></aside>'
        "</section>"
    )
    sections = _create_minimal_epub3_and_sections(
        epub_in,
        chapter_body_xhtml=body,
        blocks=[("line-c", "Poem", 0, "Second stanza.")],
    )
    (tmp_path / "image.png").write_bytes(PNG_1X1)
    moments = [
        {
            "moment_id": block,
            "section_id": "sec-1",
            "insert_after_block_id": block,
            "title_ru": "Иллюстрация",
            "image_path": "missing.png" if block == "missing" else "image.png",
        }
        for block in ("line-c", "nested", "line-b", "plain", "missing", "unmatched")
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"schema_version": 1, "moments": moments}), encoding="utf-8")

    result = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )

    assert [item["match_strategy"] for item in result["embedded"]] == [
        "exact",
        "block_id",
        "block_id",
        "block_id",
        "section_end",
    ]
    assert [item["moment_id"] for item in result["failed_embeds"]] == ["missing"]
    assert "missing.png" in result["failed_embeds"][0]["error"]
    with zipfile.ZipFile(epub_out) as archive:
        root, _ = _parse_xml(archive.read("OEBPS/Text/ch1.xhtml"))
    ns = {"x": XHTML_NS}
    chapter = root.find(".//x:section", ns)
    assert chapter is not None
    assert len(chapter.findall(".//x:figure", ns)) == 5
    assert [
        img.get("src")
        if (img := child.find("x:img", ns)) is not None
        else child.get("id")
        for child in chapter
    ] == [
        "quote",
        "../images/line-c.png",
        "../images/line-b.png",
        "list",
        "../images/nested.png",
        "paragraph",
        "../images/plain.png",
        "ending",
        "../images/unmatched.png",
        "notes",
    ]


def test_embed_illustrations_figcaption_and_lang_xml_lang_by_content(tmp_path: Path) -> None:
    epub_in = tmp_path / "langs.epub"
    epub_out = tmp_path / "langs-out.epub"
    imgs = []
    for idx in range(6):
        p = tmp_path / f"l{idx}.png"
        p.write_bytes(PNG_1X1)
        imgs.append(p)

    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-ru-alt",
                        "section_id": "sec-1",
                        "title_ru": "Платформа 9¾ и сова",
                        "caption_en": "An owl watches Privet Drive & signs",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(imgs[0]),
                    },
                    {
                        "moment_id": "m-empty-alt",
                        "section_id": "sec-1",
                        "title_ru": "   ",
                        "caption": "Legacy caption without guaranteed language",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(imgs[1]),
                    },
                    {
                        "moment_id": "m-digits-alt",
                        "section_id": "sec-1",
                        "title_ru": "123 — !",
                        "caption_en": "   ",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(imgs[2]),
                    },
                    {
                        "moment_id": "m-latin-alt",
                        "section_id": "sec-1",
                        "title_ru": "Harry Potter on Privet Drive",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(imgs[3]),
                    },
                    {
                        "moment_id": "m-mixed-alt",
                        "section_id": "sec-1",
                        "title_ru": "Owl — сова",
                        "insert_after_block_id": "blk-3",
                        "image_path": str(imgs[4]),
                    },
                    {
                        "moment_id": "m-blank-cap-en-legacy-fallback",
                        "section_id": "sec-1",
                        "title_ru": "Замок в горах",
                        "caption_en": "   ",
                        "caption": "Старое поле подписи",
                        "insert_after_block_id": "blk-3",
                        "image_path": str(imgs[5]),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 6
    assert summary["failed_embeds"] == []

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert "ns0:" not in ch_xml
        root = ET.fromstring(ch_xml.encode("utf-8"))
        figures = [el for el in root.iter() if el.tag == f"{{{XHTML_NS}}}figure"]
        assert len(figures) == 6

        expected_img_langs = ["ru", None, None, None, None, "ru"]
        expected_cap_langs = ["en", None, None, None, None, None]
        expected_has_cap = [True, True, False, False, False, True]
        for fig, exp_img_lang, exp_cap_lang, has_cap in zip(
            figures, expected_img_langs, expected_cap_langs, expected_has_cap, strict=True
        ):
            img = fig.find(f"{{{XHTML_NS}}}img")
            assert img is not None
            assert img.attrib.get("width") == "1"
            assert img.attrib.get("height") == "1"
            if exp_img_lang is None:
                assert "lang" not in img.attrib
                assert f"{{{XML_NS}}}lang" not in img.attrib
            else:
                assert img.attrib.get("lang") == exp_img_lang
                assert img.attrib.get(f"{{{XML_NS}}}lang") == exp_img_lang

            cap = fig.find(f"{{{XHTML_NS}}}figcaption")
            assert (cap is not None) is has_cap
            if cap is not None:
                assert cap.attrib.get("class") == "lg-illustration-caption"
                if exp_cap_lang is not None:
                    assert cap.attrib.get("lang") == exp_cap_lang
                    assert cap.attrib.get(f"{{{XML_NS}}}lang") == exp_cap_lang
                else:
                    assert "lang" not in cap.attrib
                    assert f"{{{XML_NS}}}lang" not in cap.attrib

        css = zf.read("OEBPS/linguary.css").decode("utf-8")
        assert ".lg-illustration-caption {" in css
        assert "color: inherit;" in css
        assert "#555" not in css

    _assert_epub_valid(epub_out, tmp_path)


def test_adapter_port_returns_typed_result_and_maps_fatal_errors(tmp_path: Path) -> None:
    adapter = EpubIllustrationEmbedderAdapter()
    epub_in = tmp_path / "port.epub"
    epub_out = tmp_path / "port-out.epub"
    img_path = tmp_path / "ok.png"
    img_path.write_bytes(PNG_1X1)
    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "p1",
                        "section_id": "sec-1",
                        "title_ru": "Порт",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(img_path),
                    },
                    {
                        "moment_id": "p-bad",
                        "section_id": "sec-1",
                        "title_ru": "Нет файла",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(tmp_path / "missing.png"),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = adapter.embed(
        EmbedIllustrationsRequest(
            epub_path=str(epub_in),
            manifest_path=str(manifest_path),
            sections=sections,
            output_path=str(epub_out),
        )
    )
    assert result.epub_path == str(epub_out)
    assert result.images_embedded == 1
    assert len(result.embedded) == 1
    assert result.embedded[0].moment_id == "p1"
    assert (result.embedded[0].width, result.embedded[0].height) == (1, 1)
    assert len(result.failed_embeds) == 1
    assert result.failed_embeds[0].moment_id == "p-bad"

    # Missing EPUB
    with pytest.raises(EpubIllustrationEmbedError):
        adapter.embed(
            EmbedIllustrationsRequest(
                epub_path=str(tmp_path / "absent.epub"),
                manifest_path=str(manifest_path),
                sections=sections,
            )
        )

    # Corrupt ZIP archive
    bad_zip = tmp_path / "not_a_zip.epub"
    bad_zip.write_bytes(b"not a zip")
    with pytest.raises(EpubIllustrationEmbedError):
        adapter.embed(
            EmbedIllustrationsRequest(
                epub_path=str(bad_zip),
                manifest_path=str(manifest_path),
                sections=sections,
            )
        )

    # Malformed manifest JSON
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text("{broken json", encoding="utf-8")
    with pytest.raises(EpubIllustrationEmbedError):
        adapter.embed(
            EmbedIllustrationsRequest(
                epub_path=str(epub_in),
                manifest_path=str(bad_manifest),
                sections=sections,
            )
        )

    # Invalid style
    with pytest.raises(EpubIllustrationEmbedError):
        adapter.embed(
            EmbedIllustrationsRequest(
                epub_path=str(epub_in),
                manifest_path=str(manifest_path),
                sections=sections,
                style="unknown_style",
            )
        )


def test_embed_illustrations_contiguous_multi_unit_poem_nested_css_doctype_and_empty_image(
    tmp_path: Path,
) -> None:
    """Cover contiguous non-lg-cont split, lg-poem stanza match, nested CSS, DOCTYPE, and empty/dir image rejection."""
    epub_in = tmp_path / "edge.epub"
    epub_out = tmp_path / "edge-out.epub"
    img1 = tmp_path / "multi.png"
    img2 = tmp_path / "poem.png"
    empty_img = tmp_path / "empty.png"
    img_dir = tmp_path / "a_dir.png"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(PNG_1X1)
    empty_img.write_bytes(b"")
    img_dir.mkdir()

    # Nested stylesheet `styles/linguary.css` without trailing newline + chapter with <!DOCTYPE html>
    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>\n'
    )
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:opf="http://www.idpf.org/2007/opf" '
        'version="3.0" unique-identifier="pub-id">\n'
        "  <metadata>"
        '<dc:identifier id="pub-id">urn:uuid:22222222-2222-3333-4444-555555555555</dc:identifier>'
        '<dc:title opf:file-as="Edge Book">Edge Book</dc:title>'
        "<dc:language>en</dc:language>"
        "</metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="styles/linguary.css" media-type="text/css"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        '  <spine><itemref idref="ch1"/></spine>\n'
        "</package>\n"
    )
    chapter_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><meta charset="utf-8"/><title>Ch1</title></head>'
        "<body><section>"
        '<div class="lg-unit"><p class="lg-src">Alpha first slice.</p></div>'
        '<div class="lg-unit"><p class="lg-src">Alpha second slice.</p></div>'
        '<div class="lg-unit lg-poem"><p class="lg-src">Roses are red<br/>Violets are blue</p></div>'
        "</section></body></html>\n"
    )
    _write_epub_zip(
        epub_in,
        {
            "META-INF/container.xml": container_xml.encode("utf-8"),
            "OEBPS/content.opf": opf_xml.encode("utf-8"),
            "OEBPS/styles/linguary.css": b"body { margin: 0; }",
            "OEBPS/Text/ch1.xhtml": chapter_xhtml.encode("utf-8"),
        },
    )
    sections = {
        "sec-1": IllustrationSectionMapping(
            section_id="sec-1",
            source_resource_path="Text/ch1.xhtml",
            blocks=(
                IllustrationBlockMapping(
                    id="blk-multi",
                    type="Paragraph",
                    order=0,
                    text="Alpha first slice. Alpha second slice.",
                ),
                IllustrationBlockMapping(
                    id="blk-poem",
                    type="Poem",
                    order=1,
                    text="Violets are blue",
                ),
            ),
        )
    }

    manifest_path = tmp_path / "edge_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-multi",
                        "section_id": "sec-1",
                        "title_ru": "Склейка без lg-cont",
                        "insert_after_block_id": "blk-multi",
                        "image_path": str(img1),
                    },
                    {
                        "moment_id": "m-poem",
                        "section_id": "sec-1",
                        "title_ru": "Стих",
                        "insert_after_block_id": "blk-poem",
                        "image_path": str(img2),
                    },
                    {
                        "moment_id": "m-empty",
                        "section_id": "sec-1",
                        "title_ru": "Пустой файл",
                        "insert_after_block_id": "blk-multi",
                        "image_path": str(empty_img),
                    },
                    {
                        "moment_id": "m-dir",
                        "section_id": "sec-1",
                        "title_ru": "Каталог вместо файла",
                        "insert_after_block_id": "blk-multi",
                        "image_path": str(img_dir),
                    },
                    {
                        "moment_id": "m-missing-path",
                        "section_id": "sec-1",
                        "title_ru": "Пустой image_path",
                        "insert_after_block_id": "blk-multi",
                        "image_path": "   ",
                    },
                    {
                        "moment_id": "m-missing-sec",
                        "section_id": "",
                        "title_ru": "Пустой section_id",
                        "insert_after_block_id": "blk-multi",
                        "image_path": str(img1),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = embed_illustrations_into_epub(
        epub_path=epub_in, sections=sections, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 2
    assert summary["css_updated"] is True
    assert [item["match_strategy"] for item in summary["embedded"]] == ["exact", "exact"]
    assert {item["moment_id"] for item in summary["failed_embeds"]} == {
        "m-empty",
        "m-dir",
        "m-missing-path",
        "m-missing-sec",
    }

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert "<!DOCTYPE html>" in ch_xml
        assert (
            ch_xml.index("Alpha second slice.")
            < ch_xml.index("Склейка без lg-cont")
            < ch_xml.index("Violets are blue")
            < ch_xml.index("Стих")
        )
        css = zf.read("OEBPS/styles/linguary.css").decode("utf-8")
        assert ".lg-illustration {" in css


def test_embed_illustrations_xml_encoding_and_container_manifest_validation(tmp_path: Path) -> None:
    """Cover UTF-32 XML decoding and invalid manifest/container/OPF structures."""
    xml_doc = '<?xml version="1.0" encoding="UTF-32"?><html xmlns="http://www.w3.org/1999/xhtml"><body/></html>'
    for enc in ("utf-32", "utf-32-be", "utf-32-le"):
        root, _ = _parse_xml(xml_doc.encode(enc))
        assert root.tag == f"{{{XHTML_NS}}}html"

    # Invalid manifest structures
    epub_in = tmp_path / "valid.epub"
    sections = _create_minimal_epub3_and_sections(epub_in, chapter_href="Text/ch1.xhtml")

    list_manifest = tmp_path / "list.json"
    list_manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        embed_illustrations_into_epub(
            epub_path=epub_in, sections=sections, manifest_path=list_manifest
        )

    bad_moments = tmp_path / "bad_moments.json"
    bad_moments.write_text('{"moments": "oops"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        embed_illustrations_into_epub(
            epub_path=epub_in, sections=sections, manifest_path=bad_moments
        )

    ok_manifest = tmp_path / "ok.json"
    ok_manifest.write_text('{"moments": []}', encoding="utf-8")

    # Missing META-INF/container.xml
    no_container_epub = tmp_path / "no_container.epub"
    _write_epub_zip(no_container_epub, {"OEBPS/content.opf": b"<package/>"})
    with pytest.raises(ValueError, match=r"META-INF/container\.xml"):
        embed_illustrations_into_epub(
            epub_path=no_container_epub, sections=sections, manifest_path=ok_manifest
        )

    # Missing <manifest> in OPF
    no_manifest_epub = tmp_path / "no_manifest.epub"
    _write_epub_zip(
        no_manifest_epub,
        {
            "META-INF/container.xml": (
                b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                b'<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>'
            ),
            "OEBPS/content.opf": b'<package xmlns="http://www.idpf.org/2007/opf" version="3.0"/>',
        },
    )
    with pytest.raises(ValueError, match="missing <manifest>"):
        embed_illustrations_into_epub(
            epub_path=no_manifest_epub, sections=sections, manifest_path=ok_manifest
        )

