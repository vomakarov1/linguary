"""Unit and integration tests for the illustration embedder shim (`scripts/embed_illustrations.py`)."""

from __future__ import annotations

import ast
import builtins
import importlib
import importlib.util
import json
import random
import shutil
import sqlite3
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
EMBED_SCRIPT_PATH = SKILL_DIR / "scripts" / "embed_illustrations.py"

XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
OPF_NS = "http://www.idpf.org/2007/opf"
XML_NS = "http://www.w3.org/XML/1998/namespace"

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


def _load_embed():
    assert EMBED_SCRIPT_PATH.is_file(), f"Missing {EMBED_SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location("test_linguary_embed_illustrations", EMBED_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_epub_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        mime_info = zipfile.ZipInfo("mimetype")
        mime_info.compress_type = zipfile.ZIP_STORED
        zf.writestr(mime_info, b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)


def _assert_epubcheck_zero_issues(epub_path: Path, tmp_path: Path) -> None:
    epubcheck_bin = shutil.which("epubcheck")
    if not epubcheck_bin:
        pytest.skip("epubcheck binary not available in PATH")
    report_path = tmp_path / f"{epub_path.stem}-epubcheck.json"
    proc = subprocess.run(  # noqa: S603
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


def _create_minimal_epub3_and_db(
    epub_path: Path,
    db_path: Path,
    *,
    opf_dir: str = "OEBPS",
    chapter_href: str = "Text/ch1.xhtml",
    db_source_resource_path: str | None = None,
    chapter_body_xhtml: str | None = None,
    db_blocks: list[tuple[str, str, int, str]] | None = None,
    extra_manifest_items: str = "",
    extra_files: dict[str, bytes] | None = None,
    initial_css: str = "body { font-family: serif; }\n",
) -> None:
    """Create a valid EPUB 3 archive + matching SQLite `linguary.db` for tests."""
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
        "<head><meta charset=\"utf-8\"/><title>Contents</title></head>\n"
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

    if db_blocks is None:
        db_blocks = [
            ("blk-pb", "PageBreak", 0, ""),
            ("blk-h1", "Heading", 1, "Chapter One"),
            ("blk-1", "Paragraph", 2, "First paragraph text."),
            ("blk-2", "Paragraph", 3, "Second paragraph text."),
            ("blk-3", "Paragraph", 4, "Third paragraph text."),
        ]

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE sections (
                id VARCHAR PRIMARY KEY,
                book_id VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                "order" INTEGER NOT NULL,
                source_resource_path VARCHAR NOT NULL
            );
            CREATE TABLE document_blocks (
                id VARCHAR PRIMARY KEY,
                book_id VARCHAR NOT NULL,
                section_id VARCHAR NOT NULL,
                type VARCHAR NOT NULL,
                "order" INTEGER NOT NULL,
                text TEXT NOT NULL
            );
            """
        )
        conn.execute(
            'INSERT INTO sections (id, book_id, title, "order", source_resource_path) VALUES (?, ?, ?, ?, ?)',
            ("sec-1", "book-1", "Chapter 1", 0, db_source_resource_path or chapter_href),
        )
        for bid, btype, border, btext in db_blocks:
            conn.execute(
                'INSERT INTO document_blocks (id, book_id, section_id, type, "order", text) VALUES (?, ?, ?, ?, ?, ?)',
                (bid, "book-1", "sec-1", btype, border, btext),
            )
        conn.commit()
    finally:
        conn.close()


def test_embed_illustrations_uses_stdlib_only() -> None:
    """Thin Python shim imports only stdlib + `linguary` (direct delegation, no subprocess)."""
    assert EMBED_SCRIPT_PATH.is_file(), f"Missing {EMBED_SCRIPT_PATH}"
    tree = ast.parse(EMBED_SCRIPT_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
    allowed = sys.stdlib_module_names | {"linguary"}
    disallowed = imported_roots - allowed
    assert not disallowed, f"Disallowed imports in embed_illustrations.py: {sorted(disallowed)}"
    assert "linguary" in imported_roots
    assert "subprocess" not in imported_roots


def test_embed_illustrations_inserts_figure_manifest_css_and_passes_epubcheck(tmp_path: Path) -> None:
    epub_in = tmp_path / "book.epub"
    epub_out = tmp_path / "book-ill.epub"
    db_path = tmp_path / "linguary.db"
    img_path = tmp_path / "m1.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "illustrations_manifest.json"

    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 1
    assert summary["failed_embeds"] == []
    assert summary["css_updated"] is True
    assert summary["embedded"][0]["match_strategy"] == "exact"

    with zipfile.ZipFile(epub_out, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert zf.read("mimetype") == b"application/epub+zip"
        assert "OEBPS/images/m1.png" in zf.namelist()
        assert zf.read("OEBPS/images/m1.png") == PNG_1X1

        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert "ns0:" not in ch_xml
        assert "ns1:" not in ch_xml
        assert '<figure class="lg-illustration">' in ch_xml
        assert 'src="../images/m1.png"' in ch_xml
        assert 'alt="Сова на фонарном столбе"' in ch_xml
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

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_split_multi_unit_block_inserts_after_last_lg_cont(tmp_path: Path) -> None:
    epub_in = tmp_path / "split.epub"
    epub_out = tmp_path / "split-out.epub"
    db_path = tmp_path / "linguary.db"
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
    db_blocks = [
        ("blk-long", "Paragraph", 0, "Part one of long block. Part two of long block. Part three of long block."),
        ("blk-next", "Paragraph", 1, "Next separate paragraph."),
    ]
    _create_minimal_epub3_and_db(
        epub_in, db_path, chapter_href="ch1.xhtml", chapter_body_xhtml=body, db_blocks=db_blocks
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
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

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_ordinal_fallback_and_section_end_fallback(tmp_path: Path) -> None:
    epub_in = tmp_path / "fallback.epub"
    epub_out = tmp_path / "fallback-out.epub"
    db_path = tmp_path / "linguary.db"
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
    db_blocks = [
        ("blk-a", "Paragraph", 0, "Completely different alpha wording in DB."),
        ("blk-b", "Paragraph", 1, "Completely different beta wording in DB."),
        ("blk-c", "Paragraph", 2, "Completely different gamma wording in DB."),
    ]
    _create_minimal_epub3_and_db(
        epub_in, db_path, chapter_href="ch1.xhtml", chapter_body_xhtml=body, db_blocks=db_blocks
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 2
    assert summary["embedded"][0]["match_strategy"] == "ordinal"
    assert summary["embedded"][1]["match_strategy"] == "section_end"

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        # Ordinal match placed after second unit ("Rendered beta...") before third ("Rendered gamma...")
        assert (
            ch_xml.index("Rendered beta")
            < ch_xml.index("По порядковому индексу")
            < ch_xml.index("Rendered gamma")
        )
        # Section-end fallback placed after last unit and BEFORE trailing endnotes section
        assert (
            ch_xml.index("Rendered gamma")
            < ch_xml.index("В конец секции")
            < ch_xml.index("Chapter endnote.")
        )

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_multiple_same_block_uuid_ncname_and_collision_safety(tmp_path: Path) -> None:
    epub_in = tmp_path / "multi.epub"
    epub_out = tmp_path / "multi-out.epub"
    db_path = tmp_path / "linguary.db"
    img1 = tmp_path / "first.png"
    img2 = tmp_path / "second.jpg"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(JPEG_1X1)
    existing_cover = JPEG_1X1[:2] + b"\xff\xfe\x00\x09COVER12" + JPEG_1X1[2:]
    manifest_path = tmp_path / "manifest.json"

    _create_minimal_epub3_and_db(
        epub_in,
        db_path,
        chapter_href="Text/ch1.xhtml",
        db_source_resource_path="OEBPS/Text/ch1.xhtml",  # already prefixed with opf_dir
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
                        "moment_id": "123e4567",  # leading digit AND collides with existing manifest id
                        "section_id": "sec-1",
                        "title_ru": "Первая сцена",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img1),
                        "filename": "cover.png",
                    },
                    {
                        "moment_id": "123e4567",  # same moment_id + collides with cover.jpg!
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 2
    assert summary["failed_embeds"] == []

    with zipfile.ZipFile(epub_out, "r") as zf:
        # Existing cover.jpg MUST NOT be overwritten
        assert zf.read("OEBPS/images/cover.jpg") == existing_cover

        opf_root = ET.fromstring(zf.read("OEBPS/content.opf"))  # noqa: S314
        manifest_items = [el for el in opf_root.iter() if el.tag == f"{{{OPF_NS}}}item"]
        ids = [el.attrib["id"] for el in manifest_items]
        hrefs = [el.attrib["href"] for el in manifest_items]
        assert len(ids) == len(set(ids)), f"Duplicate manifest IDs: {ids}"
        assert len(hrefs) == len(set(hrefs)), f"Duplicate manifest hrefs: {hrefs}"

        ill_ids = [item_id for item_id in ids if item_id.startswith("lg-ill-")]
        assert len(ill_ids) == 3  # 1 pre-existing + 2 newly embedded
        for item_id in ill_ids:
            assert item_id[0].isalpha(), f"Manifest ID must start with letter (NCName): {item_id}"

        # Both figures appear AFTER blk-2 in manifest order ("Первая сцена" before "Вторая сцена")
        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        pos_b2 = ch_xml.index("Second paragraph")
        pos_f1 = ch_xml.index("Первая сцена")
        pos_f2 = ch_xml.index("Вторая сцена")
        pos_b3 = ch_xml.index("Third paragraph text.")
        assert pos_b2 < pos_f1 < pos_f2 < pos_b3

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_css_idempotency_and_in_place_atomic_update(tmp_path: Path) -> None:
    epub_path = tmp_path / "inplace.epub"
    db_path = tmp_path / "linguary.db"
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.jpg"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(JPEG_1X1)
    manifest1 = tmp_path / "m1.json"
    manifest2 = tmp_path / "m2.json"

    _create_minimal_epub3_and_db(epub_path, db_path, chapter_href="ch1.xhtml")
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

    mod = _load_embed()
    # First in-place run
    s1 = mod.embed_illustrations_into_epub(epub_path=epub_path, db_path=db_path, manifest_path=manifest1)
    assert s1["images_embedded"] == 1
    assert s1["css_updated"] is True

    # Second in-place run: CSS MUST NOT be duplicated!
    s2 = mod.embed_illustrations_into_epub(epub_path=epub_path, db_path=db_path, manifest_path=manifest2)
    assert s2["images_embedded"] == 1
    assert s2["css_updated"] is False

    with zipfile.ZipFile(epub_path, "r") as zf:
        assert zf.infolist()[0].filename == "mimetype"
        assert zf.infolist()[0].compress_type == zipfile.ZIP_STORED
        css = zf.read("OEBPS/linguary.css").decode("utf-8")
        assert css.count(".lg-illustration {") == 1
        assert css.count(".lg-illustration img {") == 1
        assert "figcaption" not in css

    # No leftover temporary files in tmp_path
    assert not list(tmp_path.glob("*.epub.tmp*"))
    _assert_epubcheck_zero_issues(epub_path, tmp_path)


def test_detect_image_format_magic_bytes_and_failed_embed_isolation(tmp_path: Path) -> None:
    mod = _load_embed()
    assert mod.detect_image_format(PNG_1X1) == (".png", "image/png")
    assert mod.detect_image_format(JPEG_1X1) == (".jpg", "image/jpeg")
    assert mod.detect_image_format(WEBP_1X1) == (".webp", "image/webp")

    for bad_bytes in (b"", b"not-an-image", b"\x89PNG\r\n", b"RIFF\x00\x00\x00\x00WAVE", b"<html>nope</html>"):
        with pytest.raises(ValueError):
            mod.detect_image_format(bad_bytes)

    # Integration: one corrupt image + one missing image + one valid PNG -> embeds valid one and reports 2 failures
    epub_in = tmp_path / "partial.epub"
    epub_out = tmp_path / "partial-out.epub"
    db_path = tmp_path / "linguary.db"
    good_img = tmp_path / "good.png"
    bad_img = tmp_path / "corrupt.png"
    good_img.write_bytes(PNG_1X1)
    bad_img.write_bytes(b"definitely not a png")
    manifest_path = tmp_path / "manifest.json"

    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="ch1.xhtml")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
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

    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 1
    assert len(summary["failed_embeds"]) == 2
    assert {f["moment_id"] for f in summary["failed_embeds"]} == {"bad-magic", "missing-file"}
    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_xml_escapes_title_ru_and_root_opf(tmp_path: Path) -> None:
    epub_in = tmp_path / "escape.epub"
    epub_out = tmp_path / "escape-out.epub"
    db_path = tmp_path / "linguary.db"
    img_path = tmp_path / "esc.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "manifest.json"

    special_title = """«Гарри & Хагрид»: "ключ" <1> & 'письмо'"""
    _create_minimal_epub3_and_db(epub_in, db_path, opf_dir="", chapter_href="ch1.xhtml")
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 1

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_bytes = zf.read("ch1.xhtml")
        root = ET.fromstring(ch_bytes)  # noqa: S314
        figures = [el for el in root.iter() if el.tag == f"{{{XHTML_NS}}}figure"]
        assert len(figures) == 1
        img_el = figures[0].find(f"{{{XHTML_NS}}}img")
        cap_el = figures[0].find(f"{{{XHTML_NS}}}figcaption")
        assert img_el is not None
        assert cap_el is None
        assert img_el.attrib["src"] == "images/esc_1.png"
        assert img_el.attrib["alt"] == special_title

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_cli_entrypoint(tmp_path: Path) -> None:
    epub_in = tmp_path / "cli-in.epub"
    epub_out = tmp_path / "cli-out.epub"
    db_path = tmp_path / "linguary.db"
    img_path = tmp_path / "cli.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "manifest.json"

    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "cli-m1",
                        "section_id": "sec-1",
                        "title_ru": "Сцена из CLI",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img_path),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(EMBED_SCRIPT_PATH),
            "--epub",
            str(epub_in),
            "--db",
            str(db_path),
            "--manifest",
            str(manifest_path),
            "--output",
            str(epub_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["images_embedded"] == 1
    assert payload["failed_embeds"] == []
    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_rejects_utf16_entity_declarations() -> None:
    """MAJ-7: `_parse_xml` must decode UTF-16/BOM bytes BEFORE checking for `<!ENTITY`."""
    mod = _load_embed()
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
            mod._parse_xml(payload)

    valid_utf16 = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>OK</p></body></html>'
    ).encode("utf-16")
    root, doctype = mod._parse_xml(valid_utf16)
    assert root.tag == f"{{{XHTML_NS}}}html"
    assert doctype == b"<!DOCTYPE html>"


def test_embed_illustrations_rejects_zip_slip_and_unsafe_zip_paths(tmp_path: Path) -> None:
    """MAJ-7: Reject path traversal `../`, absolute paths, and backslashes in hrefs and ZIP entries."""
    mod = _load_embed()

    # Valid relative href resolving inside archive remains allowed.
    assert mod._resolve_href_to_zip_path("OEBPS/Text", "../linguary.css") == "OEBPS/linguary.css"

    for base_dir, bad_href in (
        ("", "../../etc/passwd"),
        ("OEBPS", "../../etc/passwd"),
        ("OEBPS/Text", "../../../etc/passwd"),
        ("OEBPS", "/etc/passwd"),
        ("OEBPS", r"..\linguary.css"),
        ("OEBPS", "%2e%2e/%2e%2e/etc/passwd"),
    ):
        with pytest.raises(ValueError, match="Unsafe"):
            mod._resolve_href_to_zip_path(base_dir, bad_href)

    epub_base = tmp_path / "base.epub"
    db_path = tmp_path / "linguary.db"
    img_path = tmp_path / "ok.png"
    img_path.write_bytes(PNG_1X1)
    manifest_path = tmp_path / "manifest.json"
    _create_minimal_epub3_and_db(epub_base, db_path, chapter_href="Text/ch1.xhtml")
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

    # 1. Malicious container.xml with `../../OEBPS/content.opf`
    bad_container = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
        "<rootfiles>"
        '<rootfile full-path="../../OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>\n"
    ).encode("utf-8")
    bad_container_epub = tmp_path / "bad_container.epub"
    _write_epub_zip(bad_container_epub, {**base_files, "META-INF/container.xml": bad_container})
    out_epub = tmp_path / "should_not_write.epub"
    with pytest.raises(ValueError, match="Unsafe"):
        mod.embed_illustrations_into_epub(
            epub_path=bad_container_epub,
            db_path=db_path,
            manifest_path=manifest_path,
            output_path=out_epub,
        )
    assert not out_epub.exists()

    # 2. Malicious ZIP member with `../`
    traversal_epub = tmp_path / "traversal.epub"
    _write_epub_zip(traversal_epub, {**base_files, "../../evil.txt": b"evil"})
    with pytest.raises(ValueError, match="Unsafe"):
        mod.embed_illustrations_into_epub(
            epub_path=traversal_epub,
            db_path=db_path,
            manifest_path=manifest_path,
            output_path=out_epub,
        )
    assert not out_epub.exists()

    # 3. Malicious ZIP member with backslash
    backslash_epub = tmp_path / "backslash.epub"
    _write_epub_zip(backslash_epub, {**base_files, r"OEBPS\evil.png": PNG_1X1})
    with pytest.raises(ValueError, match="Unsafe"):
        mod.embed_illustrations_into_epub(
            epub_path=backslash_epub,
            db_path=db_path,
            manifest_path=manifest_path,
            output_path=out_epub,
        )
    assert not out_epub.exists()


def test_embed_illustrations_rejects_outside_root_symlink_tilde_and_oversized_images(
    tmp_path: Path,
) -> None:
    """MAJ-8: Reject images outside allowed_root, symlinks/symlink-dir escapes, `~`, and oversized files."""
    mod = _load_embed()
    epub_in = tmp_path / "sec.epub"
    epub_out = tmp_path / "sec-out.epub"
    db_path = tmp_path / "linguary.db"
    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")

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
        fh.truncate(mod.MAX_ILLUSTRATION_BYTES + 1)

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

    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in,
        db_path=db_path,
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
    _assert_epubcheck_zero_issues(epub_out, tmp_path)


# ---------------------------------------------------------------------------
# MR 4: Image optimization (resize <= 1000px, JPEG q=78, grayscale Nf=1 / RGB)
# ---------------------------------------------------------------------------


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
    """Generate a realistic 1024x1024 RGB book-illustration PNG in pure stdlib (~400-550 KB)."""
    w, h = 1024, 1024
    rng = random.Random(seed)  # noqa: S311 — deterministic synthetic test image generator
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


def test_embed_15_realistic_1024_pngs_monochrome_grayscale_compression_and_epubcheck(
    tmp_path: Path,
) -> None:
    """MR 4 + E5: 15 realistic 1024x1024 PNGs compress >=3x via Pillow to progressive grayscale JPEG with 0644/ZIP_STORED/width/height."""
    import stat

    mod = _load_embed()

    epub_in = tmp_path / "hp15.epub"
    epub_out = tmp_path / "hp15-opt.epub"
    db_path = tmp_path / "linguary.db"
    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")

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

    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in,
        db_path=db_path,
        manifest_path=manifest_path,
        output_path=epub_out,
    )
    assert summary["images_embedded"] == 15
    assert summary["failed_embeds"] == []
    assert summary["optimization_warnings"] == []
    assert summary["original_image_bytes"] == raw_total
    embedded_total = int(summary["embedded_image_bytes"])
    compression_ratio = raw_total / embedded_total
    assert compression_ratio >= 3.0, (
        f"Expected >=3x compression across 15 PNGs, got {compression_ratio:.2f}x "
        f"({raw_total:,} -> {embedded_total:,} bytes)"
    )

    assert stat.S_IMODE(epub_out.stat().st_mode) == 0o644
    with zipfile.ZipFile(epub_out, "r") as zf:
        opf = zf.read("OEBPS/content.opf").decode("utf-8")
        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        for idx in range(1, 16):
            zip_entry = f"OEBPS/images/ill_{idx:02d}.jpg"
            assert zip_entry in zf.namelist()
            zinfo = zf.getinfo(zip_entry)
            assert zinfo.compress_type == zipfile.ZIP_STORED
            assert zinfo.external_attr == (0o644 << 16)
            assert f'href="images/ill_{idx:02d}.jpg"' in opf
            assert f'src="../images/ill_{idx:02d}.jpg"' in ch_xml
            jpg_bytes = zf.read(zip_entry)
            sof = _parse_jpeg_sof(jpg_bytes)
            assert sof is not None, f"Invalid JPEG SOF in {zip_entry}"
            marker, width, height, nf = sof
            assert marker == 0xC2, f"Expected progressive JPEG SOF2 (0xC2), got {hex(marker)}"
            assert nf == 1, f"Expected 1-channel grayscale JPEG (Nf=1), got Nf={nf}"
            assert max(width, height) <= 1000, f"Expected max side <= 1000, got {width}x{height}"
        assert 'width="' in ch_xml and 'height="' in ch_xml
        assert 'media-type="image/jpeg"' in opf
        assert 'media-type="image/png"' not in opf

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_ink_watercolor_produces_color_rgb_jpeg_and_passes_epubcheck(
    tmp_path: Path,
) -> None:
    """MR 4 + E5: ink_watercolor style optimizes via Pillow to 3-channel RGB JPEG (Nf=3) <= 850px."""
    mod = _load_embed()

    epub_in = tmp_path / "wc.epub"
    epub_out = tmp_path / "wc-opt.epub"
    db_path = tmp_path / "linguary.db"
    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")

    img_path = tmp_path / "wc_scene.png"
    img_path.write_bytes(_make_realistic_1024_png(seed=777, color=True))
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
                        "image_path": str(img_path),
                        "filename": "wc_scene.png",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in,
        db_path=db_path,
        manifest_path=manifest_path,
        output_path=epub_out,
    )
    assert summary["images_embedded"] == 1
    assert summary["style"] == "ink_watercolor"
    assert summary["embedded"][0]["media_type"] == "image/jpeg"

    with zipfile.ZipFile(epub_out, "r") as zf:
        jpg_bytes = zf.read("OEBPS/images/wc_scene.jpg")
        sof = _parse_jpeg_sof(jpg_bytes)
        assert sof is not None
        _marker, width, height, nf = sof
        assert nf == 3, f"Expected 3-channel RGB JPEG for ink_watercolor, got Nf={nf}"
        assert max(width, height) <= 850

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_optimize_image_backend_chain_pil_and_safe_fallback(
    tmp_path: Path,
) -> None:
    """MR E5: Shim delegates directly to Pillow optimization, emits warnings on corrupt bytes, and validates styles."""
    from linguary.adapters.epub import illustrations as core_illustrations

    mod = _load_embed()
    assert mod.optimize_image_for_epub is core_illustrations.optimize_image_for_epub
    assert mod.detect_image_format is core_illustrations.detect_image_format

    # 1. Pillow optimizes monochrome_ink (L, <=1000) and ink_watercolor (RGB, <=850) to progressive JPEG
    png_bytes = _make_realistic_1024_png(seed=321, color=True)
    opt_gray, ext_g, mime_g, backend_g = mod.optimize_image_for_epub(
        png_bytes, style="monochrome_ink"
    )
    assert backend_g == "pil" and ext_g == ".jpg" and mime_g == "image/jpeg"
    sof_g = _parse_jpeg_sof(opt_gray)
    assert sof_g is not None and sof_g[0] == 0xC2 and sof_g[3] == 1 and max(sof_g[1], sof_g[2]) <= 1000

    opt_col, ext_c, mime_c, backend_c = mod.optimize_image_for_epub(
        png_bytes, style="ink_watercolor"
    )
    assert backend_c == "pil" and ext_c == ".jpg" and mime_c == "image/jpeg"
    sof_c = _parse_jpeg_sof(opt_col)
    assert sof_c is not None and sof_c[0] == 0xC2 and sof_c[3] == 3 and max(sof_c[1], sof_c[2]) <= 850

    # 2. Corrupt image with valid PNG magic header -> explicit per-file warning & original bytes preserved
    corrupt_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    warnings_seen: list[str] = []
    fb_bytes, fb_ext, fb_mime, fb_backend = mod.optimize_image_for_epub(
        corrupt_png,
        style="monochrome_ink",
        warn_fn=warnings_seen.append,
        label="m-corrupt (bad.png)",
    )
    assert fb_backend == "fallback"
    assert fb_bytes == corrupt_png
    assert fb_ext == ".png"
    assert fb_mime == "image/png"
    assert len(warnings_seen) == 1
    assert "m-corrupt (bad.png)" in warnings_seen[0]

    # 3. End-to-end corrupt image inside embed_illustrations_into_epub emits explicit optimization_warnings
    epub_in = tmp_path / "fail_conv.epub"
    epub_out = tmp_path / "fail_conv_out.epub"
    db_path = tmp_path / "fail_conv.db"
    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")
    img_a = tmp_path / "bad_a.png"
    img_b = tmp_path / "bad_b.png"
    img_a.write_bytes(corrupt_png)
    img_b.write_bytes(corrupt_png)
    manifest_path = tmp_path / "fail_conv_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "style": "monochrome_ink",
                "moments": [
                    {
                        "moment_id": "m-a",
                        "section_id": "sec-1",
                        "title_ru": "A",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(img_a),
                    },
                    {
                        "moment_id": "m-b",
                        "section_id": "sec-1",
                        "title_ru": "B",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img_b),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    conv_summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert conv_summary["images_embedded"] == 2
    assert len(conv_summary["optimization_warnings"]) == 2
    assert "m-a (bad_a.png)" in conv_summary["optimization_warnings"][0]
    assert "m-b (bad_b.png)" in conv_summary["optimization_warnings"][1]

    # 4. Style validation rejects typos in Python API and CLI
    with pytest.raises(ValueError, match="Unsupported illustration style"):
        mod.optimize_image_for_epub(PNG_1X1, style="monocrome_ink")
    with pytest.raises(ValueError, match="Unsupported illustration style"):
        mod.embed_illustrations_into_epub(
            epub_path=epub_in,
            db_path=db_path,
            manifest_path=manifest_path,
            output_path=epub_out,
            style="watercolor_typo",
        )
    cli_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(EMBED_SCRIPT_PATH),
            "--epub",
            str(epub_in),
            "--db",
            str(db_path),
            "--manifest",
            str(manifest_path),
            "--style",
            "monocrome_ink",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode != 0
    assert "invalid choice" in cli_proc.stderr


def test_embed_illustrations_priority0_data_block_id_and_verse_data_block_ids(
    tmp_path: Path,
) -> None:
    """MR 6A: Priority 0 matches `data-block-id` (last split slice) and per-chunk `data-block-ids`."""
    epub_in = tmp_path / "anchors.epub"
    epub_out = tmp_path / "anchors-out.epub"
    db_path = tmp_path / "anchors.db"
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
    # Intentionally mismatched DB text so only Priority 0 (`block_id`) can match accurately!
    db_blocks = [
        ("blk-split", "Paragraph", 0, "Completely different DB text for split block."),
        ("blk-v1", "Verse", 1, "Unrelated verse DB text 1"),
        ("blk-v2", "Verse", 2, "Unrelated verse DB text 2"),
        ("blk-v3", "Verse", 3, "Unrelated verse DB text 3"),
        ("blk-v4", "Verse", 4, "Unrelated verse DB text 4"),
    ]
    _create_minimal_epub3_and_db(
        epub_in, db_path, chapter_href="Text/ch1.xhtml", chapter_body_xhtml=body, db_blocks=db_blocks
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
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
    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_figcaption_caption_en_css_and_epubcheck(tmp_path: Path) -> None:
    """MR 6A: Emit `<figcaption class="lg-illustration-caption">` when `caption_en` or `caption` is set."""
    epub_in = tmp_path / "cap.epub"
    epub_out = tmp_path / "cap-out.epub"
    db_path = tmp_path / "cap.db"
    img1 = tmp_path / "c1.png"
    img2 = tmp_path / "c2.png"
    img3 = tmp_path / "c3.png"
    img1.write_bytes(PNG_1X1)
    img2.write_bytes(PNG_1X1)
    img3.write_bytes(PNG_1X1)

    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-cap-en",
                        "section_id": "sec-1",
                        "title_ru": "Сова",
                        "caption_en": "An owl watches Privet Drive & signs",
                        "insert_after_block_id": "blk-1",
                        "image_path": str(img1),
                    },
                    {
                        "moment_id": "m-cap-fallback",
                        "section_id": "sec-1",
                        "title_ru": "Улица",
                        "caption": "Quiet lane at night",
                        "insert_after_block_id": "blk-2",
                        "image_path": str(img2),
                    },
                    {
                        "moment_id": "m-no-cap",
                        "section_id": "sec-1",
                        "title_ru": "Без подписи",
                        "caption_en": "   ",
                        "insert_after_block_id": "blk-3",
                        "image_path": str(img3),
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 3

    with zipfile.ZipFile(epub_out, "r") as zf:
        root = ET.fromstring(zf.read("OEBPS/Text/ch1.xhtml"))  # noqa: S314
        figures = [el for el in root.iter() if el.tag == f"{{{XHTML_NS}}}figure"]
        assert len(figures) == 3

        cap0 = figures[0].find(f"{{{XHTML_NS}}}figcaption")
        assert cap0 is not None
        assert cap0.attrib.get("class") == "lg-illustration-caption"
        assert cap0.attrib.get("lang") == "en"
        assert cap0.attrib.get(f"{{{XML_NS}}}lang") == "en"
        assert cap0.text == "An owl watches Privet Drive & signs"

        cap1 = figures[1].find(f"{{{XHTML_NS}}}figcaption")
        assert cap1 is not None
        assert cap1.attrib.get("class") == "lg-illustration-caption"
        assert "lang" not in cap1.attrib
        assert f"{{{XML_NS}}}lang" not in cap1.attrib
        assert cap1.text == "Quiet lane at night"

        cap2 = figures[2].find(f"{{{XHTML_NS}}}figcaption")
        assert cap2 is None

        img0 = figures[0].find(f"{{{XHTML_NS}}}img")
        assert img0 is not None
        assert img0.attrib.get("lang") == "ru"
        assert img0.attrib.get(f"{{{XML_NS}}}lang") == "ru"

        css = zf.read("OEBPS/linguary.css").decode("utf-8")
        assert ".lg-illustration-caption {" in css
        assert "color: inherit;" in css
        assert "#555" not in css
        assert "figcaption" not in css

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_lang_and_xml_lang_by_actual_content_and_epubcheck(
    tmp_path: Path,
) -> None:
    """MR 8: Synchronize `lang`/`xml:lang` only for known languages; inherit for legacy/empty/ambiguous."""
    epub_in = tmp_path / "langs.epub"
    epub_out = tmp_path / "langs-out.epub"
    db_path = tmp_path / "langs.db"
    imgs = []
    for idx in range(6):
        p = tmp_path / f"l{idx}.png"
        p.write_bytes(PNG_1X1)
        imgs.append(p)

    _create_minimal_epub3_and_db(epub_in, db_path, chapter_href="Text/ch1.xhtml")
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
                        "caption_en": "An owl near platform 9 3/4",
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

    mod = _load_embed()
    summary = mod.embed_illustrations_into_epub(
        epub_path=epub_in, db_path=db_path, manifest_path=manifest_path, output_path=epub_out
    )
    assert summary["images_embedded"] == 6
    assert summary["failed_embeds"] == []

    with zipfile.ZipFile(epub_out, "r") as zf:
        ch_xml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
        assert "ns0:" not in ch_xml
        assert 'lang="ru"' in ch_xml and 'xml:lang="ru"' in ch_xml
        assert 'lang="en"' in ch_xml and 'xml:lang="en"' in ch_xml

        root = ET.fromstring(ch_xml.encode("utf-8"))  # noqa: S314
        figures = [el for el in root.iter() if el.tag == f"{{{XHTML_NS}}}figure"]
        assert len(figures) == 6

        expected_img_langs = ["ru", None, None, None, None, "ru"]
        expected_cap_langs = ["en", None, None, None, None, None]
        for fig, exp_img_lang, exp_cap_lang in zip(
            figures, expected_img_langs, expected_cap_langs, strict=True
        ):
            img = fig.find(f"{{{XHTML_NS}}}img")
            assert img is not None
            if exp_img_lang is None:
                assert "lang" not in img.attrib
                assert f"{{{XML_NS}}}lang" not in img.attrib
            else:
                assert img.attrib.get("lang") == exp_img_lang
                assert img.attrib.get(f"{{{XML_NS}}}lang") == exp_img_lang

            cap = fig.find(f"{{{XHTML_NS}}}figcaption")
            if exp_cap_lang is not None:
                assert cap is not None
                assert cap.attrib.get("lang") == exp_cap_lang
                assert cap.attrib.get(f"{{{XML_NS}}}lang") == exp_cap_lang
            elif cap is not None:
                assert "lang" not in cap.attrib
                assert f"{{{XML_NS}}}lang" not in cap.attrib

    _assert_epubcheck_zero_issues(epub_out, tmp_path)


def test_embed_illustrations_python_lt_315_uses_pure_python_helpers_without_importing_linguary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR S1: On Python < 3.15, `_CORE` is None, no `linguary.*` import happens, pure-Python helpers work, and `embed_illustrations_into_epub` raises `RuntimeError`."""
    base_mod = _load_embed()
    src_str = str(base_mod._SRC_DIR)
    clean_path = [p for p in sys.path if p != src_str]
    monkeypatch.setattr(sys, "path", list(clean_path))
    monkeypatch.setattr(sys, "version_info", (3, 13, 0, "final", 0))

    linguary_imports: list[str] = []
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "linguary" or name.startswith("linguary."):
            linguary_imports.append(name)
            raise AssertionError(f"Must not attempt to import {name!r} on Python < 3.15")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    mod_name = "test_linguary_embed_illustrations_py313"
    spec = importlib.util.spec_from_file_location(mod_name, EMBED_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec.loader.exec_module(mod)

    assert mod._CORE is None
    assert mod._core_embed_illustrations_into_epub is None
    assert mod._import_core_symbols() is None
    assert linguary_imports == []
    assert src_str not in sys.path
    assert sys.path == clean_path

    # Pure-Python helpers stay fully functional
    assert mod.detect_image_format(PNG_1X1) == (".png", "image/png")
    assert mod.detect_image_format(JPEG_1X1) == (".jpg", "image/jpeg")
    assert mod.detect_image_format(WEBP_1X1) == (".webp", "image/webp")
    with pytest.raises(ValueError, match="magic bytes"):
        mod.detect_image_format(b"not-an-image")

    assert mod.validate_illustration_style("monochrome_ink") == "monochrome_ink"
    assert mod.validate_illustration_style("  INK_WATERCOLOR ") == "ink_watercolor"
    with pytest.raises(ValueError, match="Unsupported illustration style"):
        mod.validate_illustration_style("oil_painting")
    with pytest.raises(ValueError, match="Unsupported illustration style"):
        mod.validate_illustration_style(123)

    # Direct embedding raises RuntimeError guiding caller to uv / CLI
    with pytest.raises(RuntimeError, match="not importable"):
        mod.embed_illustrations_into_epub(
            epub_path=tmp_path / "book.epub",
            db_path=tmp_path / "linguary.db",
            manifest_path=tmp_path / "manifest.json",
        )


@pytest.mark.parametrize("exc_cls", [ImportError, SyntaxError, NameError])
def test_embed_illustrations_import_failure_rolls_back_sys_path_and_modules_in_except(
    exc_cls: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR S1: On Python >= 3.15, failed core imports catch ImportError/SyntaxError/NameError and clean up inside `except`."""
    mod = _load_embed()
    src_str = str(mod._SRC_DIR)
    clean_path = [p for p in sys.path if p != src_str]
    monkeypatch.setattr(sys, "path", list(clean_path))
    monkeypatch.delitem(sys.modules, "linguary._s1_partial_embed", raising=False)

    real_import = builtins.__import__
    attempts = 0

    def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal attempts
        if name == "linguary.adapters.epub.illustrations":
            attempts += 1
            sys.modules["linguary._s1_partial_embed"] = object()  # type: ignore[assignment]
            raise exc_cls(f"simulated {exc_cls.__name__}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", failing_import)

    assert mod._import_core_symbols() is None
    assert attempts == 2
    assert src_str not in sys.path
    assert "linguary._s1_partial_embed" not in sys.modules


def test_embed_illustrations_successful_src_import_keeps_src_on_sys_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR S1: Rollback happens strictly in `except` (not `finally`), preserving `src/` on successful load."""
    mod = _load_embed()
    src_str = str(mod._SRC_DIR)
    clean_path = [p for p in sys.path if p != src_str]
    monkeypatch.setattr(sys, "path", list(clean_path))

    real_import = builtins.__import__
    attempts = 0

    def second_try_succeeds(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal attempts
        if name == "linguary.adapters.epub.illustrations":
            attempts += 1
            if attempts == 1:
                raise ModuleNotFoundError("not installed")
            assert src_str in sys.path
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", second_try_succeeds)

    loaded = mod._import_core_symbols()
    assert loaded is not None
    assert attempts == 2
    assert src_str in sys.path


