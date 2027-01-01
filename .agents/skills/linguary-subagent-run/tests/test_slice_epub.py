"""Unit tests for the pure-stdlib EPUB slicer (`scripts/slice_epub.py`)."""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
SLICE_EPUB_PATH = SKILL_DIR / "scripts" / "slice_epub.py"

OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"
XHTML_NS = "http://www.w3.org/1999/xhtml"


def _load_slice_epub():
    assert SLICE_EPUB_PATH.is_file(), f"Missing {SLICE_EPUB_PATH}"
    spec = importlib.util.spec_from_file_location("test_linguary_slice_epub", SLICE_EPUB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_epub_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)


def _make_synthetic_epub3(path: Path, *, num_chapters: int = 5) -> None:
    """Create a valid EPUB 3 book with front-matter, nested nav <ol>, and mismatched NCX dtb:uid."""
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    manifest_items = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css" href="styles/main.css" media-type="text/css"/>',
        '    <item id="cover" href="text/cover.xhtml" media-type="application/xhtml+xml"/>',
        '    <item id="titlepage" href="text/title.xhtml" media-type="application/xhtml+xml"/>',
    ]
    spine_refs = [
        '    <itemref idref="cover"/>',
        '    <itemref idref="titlepage"/>',
    ]
    for i in range(1, num_chapters + 1):
        manifest_items.append(
            f'    <item id="ch{i}" href="text/ch{i}.xhtml" media-type="application/xhtml+xml"/>'
        )
        spine_refs.append(f'    <itemref idref="ch{i}"/>')

    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid-123">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="uid-123">urn:uuid:11111111-2222-3333-4444-555555555555</dc:identifier>\n'
        "    <dc:title>Synthetic EPUB3 Test Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        '    <meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n"
        + "\n".join(manifest_items)
        + "\n  </manifest>\n"
        '  <spine toc="ncx">\n'
        + "\n".join(spine_refs)
        + "\n  </spine>\n"
        "</package>\n"
    )

    ncx_points = [
        '    <navPoint id="np-cover" playOrder="1">'
        '<navLabel><text>Cover</text></navLabel><content src="text/cover.xhtml"/>'
        "</navPoint>"
    ]
    for i in range(1, num_chapters + 1):
        ncx_points.append(
            f'    <navPoint id="np-ch{i}" playOrder="{i + 1}">'
            f"<navLabel><text>Chapter {i}</text></navLabel>"
            f'<content src="text/ch{i}.xhtml"/>'
            "</navPoint>"
        )
    ncx_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        '    <meta name="dtb:uid" content="wrong-uid-should-sync"/>\n'
        '    <meta name="dtb:depth" content="1"/>\n'
        "  </head>\n"
        "  <docTitle><text>Synthetic EPUB3 Test Book</text></docTitle>\n"
        "  <navMap>\n"
        + "\n".join(ncx_points)
        + "\n  </navMap>\n"
        "</ncx>\n"
    )

    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en" lang="en">\n'
        "<head><title>Contents</title></head>\n"
        "<body>\n"
        '  <nav epub:type="toc" id="toc">\n'
        "    <h1>Table of Contents</h1>\n"
        "    <ol>\n"
        '      <li><a href="text/cover.xhtml">Cover</a></li>\n'
        "      <li>\n"
        "        <span>Part I</span>\n"
        "        <ol>\n"
        '          <li><a href="text/ch1.xhtml">Chapter 1</a></li>\n'
        '          <li><a href="text/ch2.xhtml">Chapter 2</a>\n'
        "            <ol>\n"
        '              <li><a href="text/ch2.xhtml#sec1">Section 2.1</a></li>\n'
        '              <li><a href="text/ch3.xhtml#preview">Sneak Peek Ch3</a></li>\n'
        "            </ol>\n"
        "          </li>\n"
        "        </ol>\n"
        "      </li>\n"
        "      <li>\n"
        "        <span>Part II</span>\n"
        "        <ol>\n"
        '          <li><a href="text/ch3.xhtml">Chapter 3</a></li>\n'
        '          <li><a href="text/ch4.xhtml">Chapter 4</a></li>\n'
        '          <li><a href="text/ch5.xhtml">Chapter 5</a></li>\n'
        "        </ol>\n"
        "      </li>\n"
        "    </ol>\n"
        "  </nav>\n"
        '  <nav epub:type="landmarks">\n'
        "    <h2>Landmarks</h2>\n"
        "    <ol>\n"
        '      <li><a epub:type="cover" href="text/cover.xhtml">Cover</a></li>\n'
        '      <li><a epub:type="bodymatter" href="text/ch1.xhtml">Start of Content</a></li>\n'
        '      <li><a epub:type="backmatter" href="text/ch5.xhtml">Ending</a></li>\n'
        "    </ol>\n"
        "  </nav>\n"
        "</body>\n"
        "</html>\n"
    )

    def _xhtml(title: str, body_html: str) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
            f"<head><title>{title}</title>"
            '<link rel="stylesheet" type="text/css" href="../styles/main.css"/></head>\n'
            f"<body>{body_html}</body>\n"
            "</html>\n"
        ).encode("utf-8")

    files: dict[str, bytes] = {
        "META-INF/container.xml": container_xml.encode("utf-8"),
        "OEBPS/content.opf": opf_xml.encode("utf-8"),
        "OEBPS/toc.ncx": ncx_xml.encode("utf-8"),
        "OEBPS/nav.xhtml": nav_xhtml.encode("utf-8"),
        "OEBPS/styles/main.css": b"body { font-family: serif; }\n",
        "OEBPS/text/cover.xhtml": _xhtml("Cover", "<h1>Synthetic Book</h1>"),
        "OEBPS/text/title.xhtml": _xhtml("Title Page", "<h1>Title Page</h1>"),
    }
    for i in range(1, num_chapters + 1):
        files[f"OEBPS/text/ch{i}.xhtml"] = _xhtml(
            f"Chapter {i}",
            f'<h1 id="sec1">Chapter {i}</h1><p id="preview">Body of chapter {i}.</p>',
        )
    _write_epub_zip(path, files)


def _make_synthetic_epub2(path: Path, *, num_chapters: int = 4) -> None:
    """Create a valid EPUB 2 book with front-matter, nested NCX navPoints, mismatched dtb:uid, and guide."""
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    manifest_items = [
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css" href="main.css" media-type="text/css"/>',
        '    <item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>',
    ]
    spine_refs = ['    <itemref idref="cover"/>']
    for i in range(1, num_chapters + 1):
        manifest_items.append(
            f'    <item id="ch{i}" href="ch{i}.xhtml" media-type="application/xhtml+xml"/>'
        )
        spine_refs.append(f'    <itemref idref="ch{i}"/>')

    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">\n'
        '    <dc:identifier id="BookId" opf:scheme="UUID">urn:uuid:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee</dc:identifier>\n'
        "    <dc:title>Synthetic EPUB2 Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        + "\n".join(manifest_items)
        + "\n  </manifest>\n"
        '  <spine toc="ncx">\n'
        + "\n".join(spine_refs)
        + "\n  </spine>\n"
        "  <guide>\n"
        '    <reference type="cover" title="Cover" href="cover.xhtml"/>\n'
        '    <reference type="text" title="Chapter 1" href="ch1.xhtml"/>\n'
        f'    <reference type="other.backmatter" title="Preview" href="ch{num_chapters}.xhtml"/>\n'
        "  </guide>\n"
        "</package>\n"
    )

    ncx_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        '    <meta name="dtb:uid" content="mismatched-epub2-uid"/>\n'
        '    <meta name="dtb:depth" content="2"/>\n'
        '    <meta name="dtb:totalPageCount" content="0"/>\n'
        '    <meta name="dtb:maxPageNumber" content="0"/>\n'
        "  </head>\n"
        "  <docTitle><text>Synthetic EPUB2 Book</text></docTitle>\n"
        "  <navMap>\n"
        '    <navPoint id="np1" playOrder="1">'
        '<navLabel><text>Cover</text></navLabel><content src="cover.xhtml"/>'
        "</navPoint>\n"
        '    <navPoint id="np2" playOrder="2">'
        '<navLabel><text>Chapter 1</text></navLabel><content src="ch1.xhtml"/>'
        '      <navPoint id="np2-1" playOrder="3">'
        '<navLabel><text>Chapter 2</text></navLabel><content src="ch2.xhtml"/>'
        "      </navPoint>\n"
        "    </navPoint>\n"
        '    <navPoint id="np3" playOrder="4">'
        '<navLabel><text>Chapter 3</text></navLabel><content src="ch3.xhtml"/>'
        '      <navPoint id="np3-1" playOrder="5">'
        '<navLabel><text>Chapter 4</text></navLabel><content src="ch4.xhtml"/>'
        "      </navPoint>\n"
        "    </navPoint>\n"
        "  </navMap>\n"
        "</ncx>\n"
    )

    def _xhtml2(title: str, body: str) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml">\n'
            f"<head><title>{title}</title>"
            '<link rel="stylesheet" type="text/css" href="main.css"/></head>\n'
            f"<body>{body}</body>\n"
            "</html>\n"
        ).encode("utf-8")

    files: dict[str, bytes] = {
        "META-INF/container.xml": container_xml.encode("utf-8"),
        "OEBPS/content.opf": opf_xml.encode("utf-8"),
        "OEBPS/toc.ncx": ncx_xml.encode("utf-8"),
        "OEBPS/main.css": b"p { margin: 0; }\n",
        "OEBPS/cover.xhtml": _xhtml2("Cover", "<h1>Cover</h1>"),
    }
    for i in range(1, num_chapters + 1):
        files[f"OEBPS/ch{i}.xhtml"] = _xhtml2(
            f"Chapter {i}", f"<h1>Chapter {i}</h1><p>EPUB2 chapter {i} content.</p>"
        )
    _write_epub_zip(path, files)


def _parse_xml(data: bytes) -> ET.Element:
    return ET.fromstring(data)  # noqa: S314 — parsing synthetic test XML


def _assert_epubcheck_passes(epub_path: Path) -> None:
    epubcheck_bin = shutil.which("epubcheck")
    if not epubcheck_bin:
        pytest.skip("epubcheck binary not available in PATH")
    proc = subprocess.run(  # noqa: S603
        [epubcheck_bin, str(epub_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"epubcheck failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_slice_epub_uses_stdlib_only() -> None:
    assert SLICE_EPUB_PATH.is_file(), f"Missing {SLICE_EPUB_PATH}"
    tree = ast.parse(SLICE_EPUB_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
    non_stdlib = imported_roots - sys.stdlib_module_names
    assert not non_stdlib, f"Non-stdlib imports in slice_epub.py: {sorted(non_stdlib)}"


def test_slice_epub_trims_epub3_chapters_syncs_dtb_uid_and_nested_nav_ol(tmp_path: Path) -> None:
    slicer = _load_slice_epub()
    src = tmp_path / "book5.epub"
    dst = tmp_path / "book2.epub"
    _make_synthetic_epub3(src, num_chapters=5)

    summary = slicer.slice_epub(src, dst, max_chapters=2, keep_front_matter=True)
    assert summary["kept_chapters"] == ["OEBPS/text/ch1.xhtml", "OEBPS/text/ch2.xhtml"]
    assert summary["removed_chapters"] == [
        "OEBPS/text/ch3.xhtml",
        "OEBPS/text/ch4.xhtml",
        "OEBPS/text/ch5.xhtml",
    ]
    assert summary["dtb_uid_synced"] is True

    with zipfile.ZipFile(dst, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert zf.read("mimetype") == b"application/epub+zip"

        names = set(zf.namelist())
        assert "OEBPS/styles/main.css" in names
        assert "OEBPS/text/cover.xhtml" in names
        assert "OEBPS/text/title.xhtml" in names
        assert "OEBPS/text/ch1.xhtml" in names
        assert "OEBPS/text/ch2.xhtml" in names
        assert "OEBPS/text/ch3.xhtml" not in names
        assert "OEBPS/text/ch4.xhtml" not in names
        assert "OEBPS/text/ch5.xhtml" not in names

        # Check OPF manifest & spine
        opf_root = _parse_xml(zf.read("OEBPS/content.opf"))
        manifest_ids = {el.attrib["id"] for el in opf_root.findall(f".//{{{OPF_NS}}}manifest/{{{OPF_NS}}}item")}
        spine_idrefs = [
            el.attrib["idref"] for el in opf_root.findall(f".//{{{OPF_NS}}}spine/{{{OPF_NS}}}itemref")
        ]
        assert spine_idrefs == ["cover", "titlepage", "ch1", "ch2"]
        assert {"nav", "ncx", "css", "cover", "titlepage", "ch1", "ch2"} <= manifest_ids
        assert not ({"ch3", "ch4", "ch5"} & manifest_ids)

        # Check toc.ncx: dtb:uid synced and ch3..ch5 pruned
        ncx_root = _parse_xml(zf.read("OEBPS/toc.ncx"))
        uid_meta = [
            el for el in ncx_root.findall(f".//{{{NCX_NS}}}meta") if el.attrib.get("name") == "dtb:uid"
        ]
        assert len(uid_meta) == 1
        assert uid_meta[0].attrib["content"] == "urn:uuid:11111111-2222-3333-4444-555555555555"
        ncx_srcs = [el.attrib["src"] for el in ncx_root.findall(f".//{{{NCX_NS}}}content")]
        assert ncx_srcs == ["text/cover.xhtml", "text/ch1.xhtml", "text/ch2.xhtml"]

        # Check nav.xhtml: nested <ol> pruned cleanly (Part II gone, ch3 preview gone, ch2#sec1 kept)
        nav_root = _parse_xml(zf.read("OEBPS/nav.xhtml"))
        nav_hrefs = [el.attrib["href"] for el in nav_root.findall(f".//{{{XHTML_NS}}}a")]
        assert "text/ch1.xhtml" in nav_hrefs
        assert "text/ch2.xhtml" in nav_hrefs
        assert "text/ch2.xhtml#sec1" in nav_hrefs
        assert not any("ch3.xhtml" in h or "ch4.xhtml" in h or "ch5.xhtml" in h for h in nav_hrefs)
        nav_spans = [el.text for el in nav_root.findall(f".//{{{XHTML_NS}}}span")]
        assert "Part I" in nav_spans
        assert "Part II" not in nav_spans
        # No empty <ol> left behind
        for ol in nav_root.findall(f".//{{{XHTML_NS}}}ol"):
            assert len(list(ol)) > 0

    _assert_epubcheck_passes(dst)


def test_slice_epub_trims_epub2_ncx_and_guide_and_passes_epubcheck(tmp_path: Path) -> None:
    slicer = _load_slice_epub()
    src = tmp_path / "epub2_4ch.epub"
    dst = tmp_path / "epub2_2ch.epub"
    _make_synthetic_epub2(src, num_chapters=4)

    summary = slicer.slice_epub(src, dst, max_chapters=2, keep_front_matter=True)
    assert summary["kept_chapters"] == ["OEBPS/ch1.xhtml", "OEBPS/ch2.xhtml"]
    assert summary["removed_chapters"] == ["OEBPS/ch3.xhtml", "OEBPS/ch4.xhtml"]
    assert summary["dtb_uid_synced"] is True

    with zipfile.ZipFile(dst, "r") as zf:
        opf_root = _parse_xml(zf.read("OEBPS/content.opf"))
        guide_hrefs = [
            el.attrib["href"] for el in opf_root.findall(f".//{{{OPF_NS}}}guide/{{{OPF_NS}}}reference")
        ]
        assert "ch4.xhtml" not in guide_hrefs
        assert "ch1.xhtml" in guide_hrefs

        ncx_root = _parse_xml(zf.read("OEBPS/toc.ncx"))
        uid_meta = [
            el for el in ncx_root.findall(f".//{{{NCX_NS}}}meta") if el.attrib.get("name") == "dtb:uid"
        ]
        assert uid_meta[0].attrib["content"] == "urn:uuid:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        play_orders = [
            el.attrib.get("playOrder") for el in ncx_root.findall(f".//{{{NCX_NS}}}navPoint")
        ]
        assert play_orders == ["1", "2", "3"]

    _assert_epubcheck_passes(dst)


def test_slice_epub_no_keep_front_matter_and_cli_entrypoint(tmp_path: Path) -> None:
    src = tmp_path / "cli_book.epub"
    dst = tmp_path / "cli_book_1ch.epub"
    _make_synthetic_epub3(src, num_chapters=4)

    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SLICE_EPUB_PATH),
            str(src),
            str(dst),
            "--max-chapters",
            "1",
            "--no-keep-front-matter",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["kept_front_matter"] == []
    assert payload["kept_chapters"] == ["OEBPS/text/ch1.xhtml"]

    with zipfile.ZipFile(dst, "r") as zf:
        opf_root = _parse_xml(zf.read("OEBPS/content.opf"))
        spine_idrefs = [
            el.attrib["idref"] for el in opf_root.findall(f".//{{{OPF_NS}}}spine/{{{OPF_NS}}}itemref")
        ]
        assert spine_idrefs == ["ch1"]
        # nav.xhtml must remain in manifest & ZIP even without front-matter
        assert "OEBPS/nav.xhtml" in zf.namelist()

    _assert_epubcheck_passes(dst)


def test_slice_epub_rejects_invalid_max_chapters(tmp_path: Path) -> None:
    slicer = _load_slice_epub()
    src = tmp_path / "in.epub"
    dst = tmp_path / "out.epub"
    _make_synthetic_epub3(src, num_chapters=2)
    with pytest.raises(ValueError, match="max_chapters"):
        slicer.slice_epub(src, dst, max_chapters=0)


def test_slice_epub_heuristic_front_matter_without_landmarks(tmp_path: Path) -> None:
    """When neither landmarks nor <guide> exist, heuristic separates leading front-matter from chapters."""
    slicer = _load_slice_epub()
    src = tmp_path / "no_landmarks.epub"
    dst = tmp_path / "no_landmarks_sliced.epub"

    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="uid">urn:uuid:12345678-1234-1234-1234-1234567890ab</dc:identifier>\n'
        "    <dc:title>No Landmarks Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        '    <meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '    <item id="fm1" href="copyright.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="fm2" href="dedication.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="p1" href="chapter01.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="p2" href="chapter02.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="p3" href="chapter03.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="fm1"/>\n'
        '    <itemref idref="fm2"/>\n'
        '    <itemref idref="p1"/>\n'
        '    <itemref idref="p2"/>\n'
        '    <itemref idref="p3"/>\n'
        "  </spine>\n"
        "</package>\n"
    )
    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en" lang="en">\n'
        "<head><title>TOC</title></head>\n"
        '<body><nav epub:type="toc"><ol>'
        '<li><a href="chapter01.xhtml">One</a></li>'
        '<li><a href="chapter02.xhtml">Two</a></li>'
        '<li><a href="chapter03.xhtml">Three</a></li>'
        "</ol></nav></body></html>\n"
    )

    def _page(title: str) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
            f"<head><title>{title}</title></head><body><h1>{title}</h1><p>Text.</p></body></html>\n"
        ).encode("utf-8")

    _write_epub_zip(
        src,
        {
            "META-INF/container.xml": container_xml.encode("utf-8"),
            "content.opf": opf_xml.encode("utf-8"),
            "nav.xhtml": nav_xhtml.encode("utf-8"),
            "copyright.xhtml": _page("Copyright"),
            "dedication.xhtml": _page("Dedication"),
            "chapter01.xhtml": _page("Chapter 1"),
            "chapter02.xhtml": _page("Chapter 2"),
            "chapter03.xhtml": _page("Chapter 3"),
        },
    )

    summary = slicer.slice_epub(src, dst, max_chapters=2, keep_front_matter=True)
    assert summary["kept_front_matter"] == ["copyright.xhtml", "dedication.xhtml"]
    assert summary["kept_chapters"] == ["chapter01.xhtml", "chapter02.xhtml"]
    assert summary["removed_chapters"] == ["chapter03.xhtml"]
    _assert_epubcheck_passes(dst)


def _assert_epubcheck_zero_warnings(epub_path: Path) -> None:
    epubcheck_bin = shutil.which("epubcheck")
    if not epubcheck_bin:
        pytest.skip("epubcheck binary not available in PATH")
    proc = subprocess.run(  # noqa: S603
        [epubcheck_bin, str(epub_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, f"epubcheck failed:\n{combined}"
    assert "WARNING(" not in combined, f"epubcheck reported warnings:\n{combined}"
    assert "0 fatals / 0 errors / 0 warnings" in combined, f"Unexpected epubcheck summary:\n{combined}"


def _make_epub2_with_inline_toc_entities_and_fragments(path: Path) -> None:
    """Build a valid EPUB 2 book with inline HTML TOC, HTML named entities, DOCTYPE, and fragments."""
    xhtml11_doctype = (
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
        '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
    )
    ncx_doctype = (
        '<!DOCTYPE ncx PUBLIC "-//NISO//DTD ncx 2005-1//EN" '
        '"http://www.daisy.org/z3986/2005/ncx-2005-1.dtd">'
    )
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">\n'
        '    <dc:identifier id="BookId" opf:scheme="UUID">urn:uuid:22222222-3333-4444-5555-666666666666</dc:identifier>\n'
        "    <dc:title>EPUB2 Entities and Fragments Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>\n'
        '    <item id="contents" href="contents.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch3" href="ch3.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        '  <spine toc="ncx">\n'
        '    <itemref idref="contents"/>\n'
        '    <itemref idref="ch1"/>\n'
        '    <itemref idref="ch2"/>\n'
        '    <itemref idref="ch3"/>\n'
        "  </spine>\n"
        "  <guide>\n"
        '    <reference type="toc" title="Contents" href="contents.xhtml"/>\n'
        '    <reference type="text" title="Chapter 1" href="ch1.xhtml"/>\n'
        '    <reference type="other.late" title="Ch2 Late" href="ch2.xhtml#p3"/>\n'
        '    <reference type="other.ch3" title="Chapter 3" href="ch3.xhtml"/>\n'
        "  </guide>\n"
        "</package>\n"
    )
    ncx_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"{ncx_doctype}\n"
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        '    <meta name="dtb:uid" content="wrong-uid"/>\n'
        '    <meta name="dtb:depth" content="2"/>\n'
        '    <meta name="dtb:totalPageCount" content="0"/>\n'
        '    <meta name="dtb:maxPageNumber" content="0"/>\n'
        "  </head>\n"
        "  <docTitle><text>EPUB2 Entities and Fragments Book</text></docTitle>\n"
        "  <navMap>\n"
        '    <navPoint id="np-toc" playOrder="1">'
        '<navLabel><text>Contents</text></navLabel><content src="contents.xhtml"/>'
        "</navPoint>\n"
        '    <navPoint id="np-ch1" playOrder="2">'
        '<navLabel><text>Chapter 1</text></navLabel><content src="ch1.xhtml"/>'
        "</navPoint>\n"
        '    <navPoint id="np-ch2" playOrder="3">'
        '<navLabel><text>Chapter 2</text></navLabel><content src="ch2.xhtml#ch2-top"/>'
        '      <navPoint id="np-ch2-p1" playOrder="4">'
        '<navLabel><text>Ch2 Early</text></navLabel><content src="ch2.xhtml#p1"/>'
        "      </navPoint>\n"
        '      <navPoint id="np-ch2-p3" playOrder="5">'
        '<navLabel><text>Ch2 Late</text></navLabel><content src="ch2.xhtml#p3"/>'
        "      </navPoint>\n"
        "    </navPoint>\n"
        '    <navPoint id="np-ch3" playOrder="6">'
        '<navLabel><text>Chapter 3</text></navLabel><content src="ch3.xhtml#ch3-top"/>'
        "    </navPoint>\n"
        "  </navMap>\n"
        "</ncx>\n"
    )

    def _xhtml(title: str, body: str) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f"{xhtml11_doctype}\n"
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">\n'
            f"<head><title>{title}</title></head>\n"
            f"<body>\n{body}\n</body>\n"
            "</html>\n"
        ).encode("utf-8")

    contents_body = (
        '<div id="contents">\n'
        "  <h1>Contents</h1>\n"
        '  <p class="contents"><a href="ch1.xhtml">Chapter 1</a></p>\n'
        '  <p class="contents"><a href="ch2.xhtml#ch2-top">Chapter 2</a></p>\n'
        '  <p class="contents"><a href="ch2.xhtml#p3">Chapter 2 Late Section</a></p>\n'
        '  <p class="contents"><a href="ch3.xhtml#ch3-top"><i>Chapter 3</i></a></p>\n'
        "  <ul>\n"
        '    <li><a href="ch2.xhtml#p1">Part 2.1</a></li>\n'
        '    <li><a href="ch2.xhtml#p3">Part 2.2</a></li>\n'
        "  </ul>\n"
        "  <ul>\n"
        '    <li><a href="ch3.xhtml">Removed Part</a>\n'
        "      <ul>\n"
        '        <li><a href="ch3.xhtml#ch3-top">Removed Sub</a></li>\n'
        "      </ul>\n"
        "    </li>\n"
        "  </ul>\n"
        '  <div class="toc-div"><a href="ch3.xhtml">Removed Div Entry</a></div>\n'
        '  <p>External: <a href="https://example.com">Example</a></p>\n'
        "</div>"
    )
    ch1_body = (
        '<h1 id="ch1-top">Chapter 1</h1>\n'
        "<p>Hello&nbsp;&mdash;&nbsp;world&rsquo;s &copy; 2026 &amp; &lt;ok&gt;.</p>\n"
        '<p>See <a href="ch2.xhtml#p3">later section</a> and '
        '<a href="ch3.xhtml">chapter 3</a> and '
        '<a href="ch2.xhtml#p1">early section</a>.</p>'
    )
    ch2_body = (
        '<p class="pagebreak" id="ch2-top">&nbsp;</p>\n'
        "<h1>Chapter 2</h1>\n"
        '<p id="p1">Paragraph 1 with <a href="#fn3">note 3</a> and '
        '<a href="#p2">valid ref</a>.</p>\n'
        "<blockquote>\n"
        '  <p id="p2">Paragraph 2 inside blockquote.</p>\n'
        "</blockquote>\n"
        '<h2 id="late-heading">After Cut</h2>\n'
        '<p id="p3">Paragraph 3 with <span id="fn3">footnote 3</span>.</p>\n'
        '<div id="late-div"><p id="p4">Paragraph 4.</p></div>'
    )
    ch3_body = (
        '<h1 id="ch3-top">Chapter 3</h1>\n'
        "<p>Body of chapter 3.</p>"
    )

    _write_epub_zip(
        path,
        {
            "META-INF/container.xml": container_xml.encode("utf-8"),
            "OEBPS/content.opf": opf_xml.encode("utf-8"),
            "OEBPS/toc.ncx": ncx_xml.encode("utf-8"),
            "OEBPS/contents.xhtml": _xhtml("Contents", contents_body),
            "OEBPS/ch1.xhtml": _xhtml("Chapter 1", ch1_body),
            "OEBPS/ch2.xhtml": _xhtml("Chapter 2", ch2_body),
            "OEBPS/ch3.xhtml": _xhtml("Chapter 3", ch3_body),
        },
    )


def test_slice_epub_cleans_inline_toc_removed_fragments_and_html_entities(tmp_path: Path) -> None:
    slicer = _load_slice_epub()
    src = tmp_path / "epub2_rich.epub"
    out = tmp_path / "epub2_rich_sliced.epub"
    _make_epub2_with_inline_toc_entities_and_fragments(src)

    summary = slicer.slice_epub(
        src,
        out,
        max_chapters=2,
        keep_front_matter=True,
        max_paragraphs_last_chapter=2,
    )
    assert summary["kept_front_matter"] == ["OEBPS/contents.xhtml"]
    assert summary["kept_chapters"] == ["OEBPS/ch1.xhtml", "OEBPS/ch2.xhtml"]
    assert summary["removed_chapters"] == ["OEBPS/ch3.xhtml"]

    with zipfile.ZipFile(out, "r") as zf:
        names = set(zf.namelist())
        assert "OEBPS/ch3.xhtml" not in names

        # Inline TOC: broken chapter & fragment items removed; valid & external links kept; no empty <ul>
        toc_html = zf.read("OEBPS/contents.xhtml").decode("utf-8")
        assert "<!DOCTYPE html PUBLIC" in toc_html
        assert "ch3.xhtml" not in toc_html
        assert "ch2.xhtml#p3" not in toc_html
        assert "Removed Div Entry" not in toc_html
        assert "Removed Part" not in toc_html
        assert "ch1.xhtml" in toc_html
        assert "ch2.xhtml#ch2-top" in toc_html
        assert "ch2.xhtml#p1" in toc_html
        assert "https://example.com" in toc_html
        toc_root = _parse_xml(toc_html.encode("utf-8"))
        for ul in toc_root.findall(f".//{{{XHTML_NS}}}ul"):
            assert any(el.tag == f"{{{XHTML_NS}}}li" for el in ul)

        # ch1: EPUB 2 named entities preserved, DOCTYPE preserved, broken prose links unwrapped to <span>
        ch1_html = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        assert "<!DOCTYPE html PUBLIC" in ch1_html
        assert "\u00a0\u2014\u00a0" in ch1_html
        assert "world\u2019s \u00a9 2026" in ch1_html
        assert "&amp; &lt;ok&gt;" in ch1_html
        assert "ch2.xhtml#p3" not in ch1_html
        assert "ch3.xhtml" not in ch1_html
        assert "<span>later section</span>" in ch1_html
        assert "<span>chapter 3</span>" in ch1_html
        assert 'href="ch2.xhtml#p1"' in ch1_html

        # ch2: leaf paragraph counting (no blockquote double-count), late h2 & p3/p4 cut, local #fn3 unwrapped
        ch2_html = zf.read("OEBPS/ch2.xhtml").decode("utf-8")
        assert "<!DOCTYPE html PUBLIC" in ch2_html
        assert "Paragraph 1" in ch2_html
        assert "Paragraph 2 inside blockquote." in ch2_html
        assert "After Cut" not in ch2_html
        assert "Paragraph 3" not in ch2_html
        assert "Paragraph 4" not in ch2_html
        assert 'href="#fn3"' not in ch2_html
        assert "<span>note 3</span>" in ch2_html
        assert 'href="#p2"' in ch2_html

        # toc.ncx: DOCTYPE preserved, ch3 and ch2#p3 pruned, ch2#p1 kept
        ncx_html = zf.read("OEBPS/toc.ncx").decode("utf-8")
        assert "<!DOCTYPE ncx PUBLIC" in ncx_html
        assert "ch3.xhtml" not in ncx_html
        assert "ch2.xhtml#p3" not in ncx_html
        assert "ch2.xhtml#p1" in ncx_html

        # OPF guide: ch3 and ch2#p3 pruned
        opf_root = _parse_xml(zf.read("OEBPS/content.opf"))
        guide_hrefs = [
            el.attrib["href"] for el in opf_root.findall(f".//{{{OPF_NS}}}guide/{{{OPF_NS}}}reference")
        ]
        assert "ch3.xhtml" not in guide_hrefs
        assert "ch2.xhtml#p3" not in guide_hrefs
        assert "ch1.xhtml" in guide_hrefs

    _assert_epubcheck_zero_warnings(out)


def test_slice_epub_epub3_nav_fragment_pruning_and_cli_max_paragraphs(tmp_path: Path) -> None:
    src = tmp_path / "epub3_frag.epub"
    dst = tmp_path / "epub3_frag_sliced.epub"
    _make_synthetic_epub3(src, num_chapters=4)

    # Patch ch2.xhtml & nav.xhtml in src to include leaf blockquote, leaf li, late h3, and #p3 fragment
    with zipfile.ZipFile(src, "r") as zf:
        files = {name: zf.read(name) for name in zf.namelist() if name != "mimetype"}

    files["OEBPS/text/ch2.xhtml"] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
        "<head><title>Chapter 2</title></head>\n"
        "<body>\n"
        '  <h1 id="sec1">Chapter 2</h1>\n'
        '  <blockquote id="bq1">Direct quote paragraph 1.</blockquote>\n'
        '  <ul><li id="li2">Direct list paragraph 2.</li><li id="li3">Cut list item 3.</li></ul>\n'
        '  <h3 id="late-h3">Late Subheading</h3>\n'
        '  <p id="p3">Cut paragraph 4.</p>\n'
        "</body>\n"
        "</html>\n"
    ).encode("utf-8")
    files["OEBPS/nav.xhtml"] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en" lang="en">\n'
        "<head><title>Contents</title></head>\n"
        "<body>\n"
        '  <nav epub:type="toc" id="toc">\n'
        "    <h1>Table of Contents</h1>\n"
        "    <ol>\n"
        '      <li><a href="text/ch1.xhtml">Chapter 1</a></li>\n'
        '      <li><a href="text/ch2.xhtml">Chapter 2</a>\n'
        "        <ol>\n"
        '          <li><a href="text/ch2.xhtml#bq1">Kept Quote</a></li>\n'
        '          <li><a href="text/ch2.xhtml#p3">Cut Paragraph</a></li>\n'
        '          <li><a href="text/ch2.xhtml#late-h3">Cut Heading</a></li>\n'
        "        </ol>\n"
        "      </li>\n"
        '      <li><a href="text/ch3.xhtml">Chapter 3</a></li>\n'
        "    </ol>\n"
        "  </nav>\n"
        "</body>\n"
        "</html>\n"
    ).encode("utf-8")
    _write_epub_zip(src, files)

    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SLICE_EPUB_PATH),
            str(src),
            str(dst),
            "--max-chapters",
            "2",
            "--max-paragraphs-last-chapter",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}"

    with zipfile.ZipFile(dst, "r") as zf:
        ch2_html = zf.read("OEBPS/text/ch2.xhtml").decode("utf-8")
        assert "<!DOCTYPE html>" in ch2_html
        assert "Direct quote paragraph 1." in ch2_html
        assert "Direct list paragraph 2." in ch2_html
        assert "Cut list item 3." not in ch2_html
        assert "Late Subheading" not in ch2_html
        assert "Cut paragraph 4." not in ch2_html

        nav_html = zf.read("OEBPS/nav.xhtml").decode("utf-8")
        assert "<!DOCTYPE html>" in nav_html
        assert "text/ch2.xhtml#bq1" in nav_html
        assert "text/ch2.xhtml#p3" not in nav_html
        assert "text/ch2.xhtml#late-h3" not in nav_html
        assert "text/ch3.xhtml" not in nav_html

    _assert_epubcheck_zero_warnings(dst)


def test_slice_epub_replace_html_named_entities_and_xxe_guard() -> None:
    slicer = _load_slice_epub()
    raw = "<p>A&nbsp;&mdash;B&rsquo;s &copy; &amp; &lt;x&gt; &quot;q&quot; &apos;a&apos; <![CDATA[&nbsp;]]>&notreal;</p>"
    replaced = slicer._replace_html_named_entities(raw)
    assert "&#xa0;" in replaced
    assert "&#x2014;" in replaced
    assert "&#x2019;" in replaced
    assert "&#xa9;" in replaced
    assert "&amp;" in replaced
    assert "&lt;x&gt;" in replaced
    assert "&quot;q&quot;" in replaced
    assert "&apos;a&apos;" in replaced
    assert "<![CDATA[&nbsp;]]>" in replaced
    assert "&notreal;" in replaced

    xxe_payload = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><p>&xxe;</p>'
    with pytest.raises(ValueError, match="<!ENTITY"):
        slicer._parse_xml(xxe_payload)


def test_slice_epub_rejects_invalid_max_paragraphs_last_chapter(tmp_path: Path) -> None:
    slicer = _load_slice_epub()
    src = tmp_path / "in.epub"
    dst = tmp_path / "out.epub"
    _make_synthetic_epub3(src, num_chapters=2)
    for bad in (0, -3, True):
        with pytest.raises(ValueError, match="max_paragraphs_last_chapter"):
            slicer.slice_epub(src, dst, max_chapters=2, max_paragraphs_last_chapter=bad)


def test_slice_epub_rejects_utf16_and_bom_entity_declarations() -> None:
    """MAJ-7: `<!ENTITY` check must run AFTER decoding UTF-16 / BOM XML bytes."""
    slicer = _load_slice_epub()
    xxe_text = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE a [<!ENTITY x "boom">]><a>&x;</a>'

    payloads = [
        xxe_text.encode("utf-16"),  # UTF-16 with BOM
        xxe_text.encode("utf-16-le"),  # BOM-less UTF-16-LE
        xxe_text.encode("utf-16-be"),  # BOM-less UTF-16-BE
        b"\xfe\xff" + xxe_text.encode("utf-16-be"),  # Explicit UTF-16-BE BOM
        xxe_text.replace("UTF-16", "UTF-8").encode("utf-8-sig"),  # UTF-8 BOM
        '<?xml version="1.0" encoding="ISO-8859-1"?><!DOCTYPE a [<!ENTITY x "café">]><a>&x;</a>'.encode(
            "latin-1"
        ),
    ]
    for payload in payloads:
        with pytest.raises(ValueError, match="<!ENTITY"):
            slicer._parse_xml(payload)

    # Legitimate UTF-16 XML without <!ENTITY still parses cleanly and preserves DOCTYPE.
    valid_utf16 = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        "<!DOCTYPE html>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>OK</p></body></html>'
    ).encode("utf-16")
    root, doctype = slicer._parse_xml_with_doctype(valid_utf16)
    assert root.tag == f"{{{XHTML_NS}}}html"
    assert doctype == "<!DOCTYPE html>"


def test_slice_epub_rejects_zip_slip_and_unsafe_paths(tmp_path: Path) -> None:
    """MAJ-7: Reject `../` traversal escaping archive root, absolute paths, and backslashes."""
    slicer = _load_slice_epub()

    # Valid internal relative href resolving inside archive stays allowed.
    assert slicer._resolve_zip_target("OEBPS/text", "../styles/main.css") == (
        "OEBPS/styles/main.css",
        None,
    )

    for base_dir, bad_href in (
        ("", "../../etc/passwd"),
        ("OEBPS", "../../etc/passwd"),
        ("OEBPS/text", "../../../etc/passwd"),
        ("OEBPS", "/etc/passwd"),
        ("OEBPS", r"..\etc\passwd"),
        ("OEBPS", "%2e%2e/%2e%2e/etc/passwd"),
    ):
        with pytest.raises(ValueError, match="Unsafe"):
            slicer._resolve_zip_target(base_dir, bad_href)

    # 1. Malicious ZIP archive with `../` entry must be rejected without writing output.
    base_epub = tmp_path / "base.epub"
    _make_synthetic_epub3(base_epub, num_chapters=3)
    with zipfile.ZipFile(base_epub, "r") as zf:
        base_files = {name: zf.read(name) for name in zf.namelist() if name != "mimetype"}

    traversal_epub = tmp_path / "zipslip.epub"
    _write_epub_zip(traversal_epub, {**base_files, "../../evil.txt": b"pwned"})
    out_epub = tmp_path / "should_not_exist.epub"
    with pytest.raises(ValueError, match="Unsafe"):
        slicer.slice_epub(traversal_epub, out_epub, max_chapters=1)
    assert not out_epub.exists()

    # 2. Malicious ZIP archive with backslash in entry name must be rejected.
    backslash_epub = tmp_path / "backslash.epub"
    _write_epub_zip(backslash_epub, {**base_files, r"OEBPS\evil.xhtml": b"<html/>"})
    with pytest.raises(ValueError, match="Unsafe"):
        slicer.slice_epub(backslash_epub, out_epub, max_chapters=1)
    assert not out_epub.exists()

    # 3. Malicious container.xml with traversal full-path must be rejected.
    bad_container = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="../../OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    ).encode("utf-8")
    bad_container_epub = tmp_path / "bad_container.epub"
    _write_epub_zip(bad_container_epub, {**base_files, "META-INF/container.xml": bad_container})
    with pytest.raises(ValueError, match="Unsafe"):
        slicer.slice_epub(bad_container_epub, out_epub, max_chapters=1)
    assert not out_epub.exists()


def test_slice_epub_in_place_atomic_write_preserves_valid_epub(tmp_path: Path) -> None:
    """MIN-1: Calling `slice_epub(ep, ep, ...)` atomically updates the file without EOFError."""
    slicer = _load_slice_epub()
    epub = tmp_path / "inplace.epub"
    _make_synthetic_epub3(epub, num_chapters=5)

    # Pad chapters with substantial content so non-atomic truncation would fail mid-read.
    with zipfile.ZipFile(epub, "r") as zf:
        files = {name: zf.read(name) for name in zf.namelist() if name != "mimetype"}
    pad = " ".join(["Padding sentence for atomic write verification."] * 4000)
    for i in range(1, 6):
        files[f"OEBPS/text/ch{i}.xhtml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
            f"<head><title>Chapter {i}</title>"
            '<link rel="stylesheet" type="text/css" href="../styles/main.css"/></head>\n'
            f'<body><h1 id="sec1">Chapter {i}</h1><p id="preview">{pad}</p></body>\n'
            "</html>\n"
        ).encode("utf-8")
    _write_epub_zip(epub, files)

    summary = slicer.slice_epub(epub, epub, max_chapters=2, keep_front_matter=True)
    assert summary["kept_chapters"] == ["OEBPS/text/ch1.xhtml", "OEBPS/text/ch2.xhtml"]
    assert summary["removed_chapters"] == [
        "OEBPS/text/ch3.xhtml",
        "OEBPS/text/ch4.xhtml",
        "OEBPS/text/ch5.xhtml",
    ]

    with zipfile.ZipFile(epub, "r") as zf:
        assert zf.testzip() is None
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert "OEBPS/text/ch1.xhtml" in zf.namelist()
        assert "OEBPS/text/ch2.xhtml" in zf.namelist()
        assert "OEBPS/text/ch3.xhtml" not in zf.namelist()

    assert not list(tmp_path.glob("*.epub.tmp*"))
    _assert_epubcheck_passes(epub)


def test_slice_epub_sets_0644_permissions_and_zip_stored_for_media(tmp_path: Path) -> None:
    """MR E5: Output EPUB has 0644 permissions, 0o644<<16 ZIP attrs, and ZIP_STORED for media."""
    import stat

    slicer = _load_slice_epub()
    src = tmp_path / "media_src.epub"
    dst = tmp_path / "media_dst.epub"
    _make_synthetic_epub3(src, num_chapters=3)

    with zipfile.ZipFile(src, "r") as zf:
        files = {name: zf.read(name) for name in zf.namelist() if name != "mimetype"}
    files["OEBPS/images/cover.jpg"] = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    files["OEBPS/content.opf"] = files["OEBPS/content.opf"].replace(
        b'<item id="css" href="styles/main.css" media-type="text/css"/>',
        b'<item id="css" href="styles/main.css" media-type="text/css"/>\n'
        b'    <item id="img-cover" href="images/cover.jpg" media-type="image/jpeg"/>',
    )
    _write_epub_zip(src, files)

    slicer.slice_epub(src, dst, max_chapters=2, keep_front_matter=True)
    assert stat.S_IMODE(dst.stat().st_mode) == 0o644

    with zipfile.ZipFile(dst, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert infos[0].external_attr == (0o644 << 16)
        for info in infos[1:]:
            assert info.external_attr == (0o644 << 16), f"Bad external_attr for {info.filename}"
            if info.filename.endswith(".jpg"):
                assert info.compress_type == zipfile.ZIP_STORED
            else:
                assert info.compress_type == zipfile.ZIP_DEFLATED




