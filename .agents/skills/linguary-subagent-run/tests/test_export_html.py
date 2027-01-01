"""Unit and security tests for the static HTML exporter shim (`scripts/export_html.py`)."""

from __future__ import annotations

import ast
import base64
import builtins
import importlib.util
import json
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
EXPORT_HTML_PATH = SKILL_DIR / "scripts" / "export_html.py"

PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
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


def _load_export_html():
    assert EXPORT_HTML_PATH.is_file(), f"Missing {EXPORT_HTML_PATH}"
    spec = importlib.util.spec_from_file_location("test_linguary_export_html", EXPORT_HTML_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


export_html = _load_export_html()


def _write_epub(epub_path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(epub_path, "w") as zf:
        mime = zipfile.ZipInfo("mimetype")
        mime.compress_type = zipfile.ZIP_STORED
        zf.writestr(mime, b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)


def _sample_epub_files() -> dict[str, bytes]:
    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>\n"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata>\n"
        '    <dc:identifier id="uid">urn:uuid:11111111-2222-3333-4444-555555555555</dc:identifier>\n'
        "    <dc:title>Adapted Demo Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        '    <item id="img-owl" href="images/owl.png" media-type="image/png"/>\n'
        '    <item id="img-cover" href="images/cover.jpg" media-type="image/jpeg"/>\n'
        '    <item id="legend" href="linguary/legend.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="sources" href="linguary/pronunciation-sources.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="legend"/>\n'
        '    <itemref idref="ch1"/>\n'
        '    <itemref idref="sources" linear="no"/>\n'
        "  </spine>\n"
        "</package>\n"
    )
    legend_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="ru">\n'
        '<head><title>Как устроена эта книга</title>'
        '<link rel="stylesheet" type="text/css" href="../linguary.css"/></head>\n'
        '<body><h1>Как устроена эта книга</h1>'
        '<p id="intro">Перейти к <a href="../Text/ch1.xhtml#fn1">сноске 1</a> и '
        '<a href="pronunciation-sources.xhtml">источникам</a>.</p>'
        "</body></html>\n"
    )
    ch1_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
        'xmlns:svg="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" lang="en">\n'
        '<head><title>Chapter 1</title>'
        '<link rel="stylesheet" type="text/css" href="../linguary.css"/></head>\n'
        '<body><section epub:type="chapter" id="ch1-wrap">'
        "<h1>Chapter 1: The Owl</h1>"
        '<div class="lg-unit"><p class="lg-src">An owl sat quietly<a href="#fn1"><sup>1</sup></a>.</p>'
        '<p class="lg-tr">Сова сидела тихо.</p></div>'
        '<figure class="lg-illustration"><img src="../images/owl.png" alt="Сова"/></figure>'
        '<svg:svg viewBox="0 0 10 10"><svg:image xlink:href="../images/cover.jpg" width="10" height="10"/></svg:svg>'
        '<ol class="lg-notes"><li id="fn1">quietly — тихо</li></ol>'
        "<p>Before<script>alert(1)</script> after</p>"
        "</section></body></html>\n"
    )
    sources_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="ru">\n'
        "<head><title>Источники</title></head>\n"
        "<body><p>NON_LINEAR_SECRET_BODY</p></body></html>\n"
    )
    return {
        "META-INF/container.xml": container_xml.encode("utf-8"),
        "OEBPS/content.opf": opf_xml.encode("utf-8"),
        "OEBPS/linguary.css": b".lg-src { font-weight: 400; }\n",
        "OEBPS/images/owl.png": PNG_1X1,
        "OEBPS/images/cover.jpg": JPEG_1X1,
        "OEBPS/linguary/legend.xhtml": legend_xhtml.encode("utf-8"),
        "OEBPS/Text/ch1.xhtml": ch1_xhtml.encode("utf-8"),
        "OEBPS/linguary/pronunciation-sources.xhtml": sources_xhtml.encode("utf-8"),
    }


def test_export_html_uses_stdlib_only() -> None:
    """Thin Python shim imports only stdlib + `linguary` and delegates to `system_facade`."""
    from linguary.composition import system_facade

    tree = ast.parse(EXPORT_HTML_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
    allowed = sys.stdlib_module_names | {"linguary"}
    disallowed = imported_roots - allowed
    assert not disallowed, f"Disallowed imports in export_html.py: {sorted(disallowed)}"
    assert "linguary" in imported_roots
    assert export_html._core_export_epub_to_html is system_facade.export_epub_to_html


def test_export_epub_to_html_renders_css_nav_images_anchors_and_skips_non_linear(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    epub_path = tmp_path / "demo.epub"
    _write_epub(epub_path, _sample_epub_files())

    out_dir = tmp_path / "html_out"
    result = export_html.export_epub_to_html(epub_path, out_dir)

    assert result["sections_count"] == 2
    assert result["skipped_non_linear"] == 1
    assert result["title"] == "Adapted Demo Book"
    assert result["stylesheets"] == ["OEBPS/linguary.css"]
    assert result["assets_count"] == 3

    index_path = Path(result["index_path"])
    assert index_path == out_dir.resolve() / "index.html"
    assert list(out_dir.iterdir()) == [index_path]
    assert not (out_dir / "assets").exists()
    content = index_path.read_text(encoding="utf-8")

    assert content.startswith("<!DOCTYPE html>")
    assert '<link rel="stylesheet"' not in content
    assert "assets/" not in content
    epub_css_pos = content.find(".lg-src { font-weight: 400; }")
    wrapper_css_pos = content.find("content-visibility: auto;")
    assert 0 < epub_css_pos < wrapper_css_pos
    assert 'href="#sec-0"' in content and 'id="sec-0"' in content
    assert 'href="#sec-1"' in content and 'id="sec-1"' in content
    assert "Как устроена эта книга" in content
    assert "Chapter 1: The Owl" in content
    assert '<nav class="lg-html-nav" lang="ru" aria-label="Содержание">' in content
    assert '<header class="lg-html-topbar" lang="ru">' in content
    assert len(re.findall(r"<h1\b", content)) == 1
    assert '<h1 lang="en">Adapted Demo Book</h1>' in content

    # linear="no" section must be skipped and link to it must not dangle
    assert "NON_LINEAR_SECRET_BODY" not in content
    assert "pronunciation-sources.xhtml" not in content

    # Internal & cross-chapter anchors rewritten to scoped IDs; no ↩ / .lg-backref
    assert 'id="sec-1--fn1"' in content
    assert content.count('href="#sec-1--fn1"') == 2
    assert "lg-backref" not in content
    assert "↩" not in content

    # Untrusted EPUB scripts stripped cleanly from <main> while preserving trailing text
    main_match = re.search(r"<main>(.*)</main>", content, re.DOTALL)
    assert main_match is not None
    assert "<script" not in main_match.group(1)
    assert "alert(1)" not in content
    assert "Before after" in content

    # Translation controls (hidden by default without JS) & inlined data: images with lazy/lang
    assert 'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>' in content
    png_data_uri = f"data:image/png;base64,{base64.b64encode(PNG_1X1).decode('ascii')}"
    jpg_data_uri = f"data:image/jpeg;base64,{base64.b64encode(JPEG_1X1).decode('ascii')}"
    assert re.search(r'<img[^>]*src="' + re.escape(png_data_uri) + r'"[^>]*loading="lazy"', content)
    assert re.search(r'<img[^>]*alt="Сова"[^>]*lang="ru"', content)
    assert f'href="{jpg_data_uri}"' in content

    # Standalone CLI entrypoint
    cli_out = tmp_path / "cli_out"
    rc = export_html.main(["--epub", str(epub_path), "--output-dir", str(cli_out)])
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert Path(cli_json["index_path"]).is_file()
    assert cli_json["sections_count"] == 2


def test_export_epub_to_html_blocks_zipslip_entries_and_hrefs(tmp_path: Path) -> None:
    # 1. Raw ZIP traversal entry (`../escape.txt`)
    zipslip_entry_epub = tmp_path / "zipslip_entry.epub"
    files = _sample_epub_files()
    files["../escape.txt"] = b"pwned"
    _write_epub(zipslip_entry_epub, files)
    with pytest.raises(ValueError, match="Unsafe ZIP entry"):
        export_html.export_epub_to_html(zipslip_entry_epub, tmp_path / "out_1")
    assert not (tmp_path / "escape.txt").exists()

    # 2. Absolute ZIP entry (`/etc/passwd`)
    abs_entry_epub = tmp_path / "abs_entry.epub"
    files_abs = _sample_epub_files()
    files_abs["/etc/passwd"] = b"root"
    _write_epub(abs_entry_epub, files_abs)
    with pytest.raises(ValueError, match="absolute path"):
        export_html.export_epub_to_html(abs_entry_epub, tmp_path / "out_2")

    # 3. Manifest href escaping archive root (`../../evil.css`)
    manifest_escape_epub = tmp_path / "manifest_escape.epub"
    files_man = _sample_epub_files()
    files_man["OEBPS/content.opf"] = files_man["OEBPS/content.opf"].replace(
        b'href="linguary.css"', b'href="../../evil.css"'
    )
    _write_epub(manifest_escape_epub, files_man)
    with pytest.raises(ValueError, match="path traversal"):
        export_html.export_epub_to_html(manifest_escape_epub, tmp_path / "out_3")

    # 4. Chapter <img src> escaping archive root (`../../../etc/passwd`)
    img_escape_epub = tmp_path / "img_escape.epub"
    files_img = _sample_epub_files()
    files_img["OEBPS/Text/ch1.xhtml"] = files_img["OEBPS/Text/ch1.xhtml"].replace(
        b'src="../images/owl.png"', b'src="../../../etc/passwd"'
    )
    _write_epub(img_escape_epub, files_img)
    with pytest.raises(ValueError, match="path traversal"):
        export_html.export_epub_to_html(img_escape_epub, tmp_path / "out_4")


def test_export_epub_to_html_blocks_zip_symlinks_and_output_symlink_escape(tmp_path: Path) -> None:
    # 1. Symlink entry inside ZIP archive
    symlink_epub = tmp_path / "symlink.epub"
    base_files = _sample_epub_files()
    with zipfile.ZipFile(symlink_epub, "w") as zf:
        for name, data in base_files.items():
            zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
        link_info = zipfile.ZipInfo("OEBPS/images/evil_link.png")
        link_info.create_system = 3
        link_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link_info, b"/etc/passwd")

    with pytest.raises(ValueError, match="symlink entry"):
        export_html.export_epub_to_html(symlink_epub, tmp_path / "out_symlink")

    # 2. No assets/ subdirectory is created; pre-existing assets symlink is untouched and external dir stays empty
    clean_epub = tmp_path / "clean.epub"
    _write_epub(clean_epub, base_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    out_dir = tmp_path / "out_escape"
    out_dir.mkdir()
    (out_dir / "assets").symlink_to(outside)

    res = export_html.export_epub_to_html(clean_epub, out_dir)
    assert Path(res["index_path"]).is_file()
    assert list(outside.iterdir()) == []
    fresh_out = tmp_path / "fresh_single_file"
    export_html.export_epub_to_html(clean_epub, fresh_out)
    assert not (fresh_out / "assets").exists()
    assert [p.name for p in fresh_out.iterdir()] == ["index.html"]

    # 3. Pre-existing symlink at output_dir/index.html escaping outside output_dir
    victim = outside / "victim.txt"
    victim.write_text("UNTOUCHED", encoding="utf-8")
    out_idx = tmp_path / "out_idx_escape"
    out_idx.mkdir()
    (out_idx / "index.html").symlink_to(victim)

    with pytest.raises(ValueError, match="escaping output_dir"):
        export_html.export_epub_to_html(clean_epub, out_idx)
    assert victim.read_text(encoding="utf-8") == "UNTOUCHED"


def test_export_epub_to_html_blocks_xml_entity_attacks(tmp_path: Path) -> None:
    xxe_payload = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&xxe;</p></body></html>\n'
    )

    # UTF-8 <!ENTITY in chapter XHTML
    xxe_ch_epub = tmp_path / "xxe_ch.epub"
    files_ch = _sample_epub_files()
    files_ch["OEBPS/Text/ch1.xhtml"] = xxe_payload.encode("utf-8")
    _write_epub(xxe_ch_epub, files_ch)
    with pytest.raises(ValueError, match="<!ENTITY"):
        export_html.export_epub_to_html(xxe_ch_epub, tmp_path / "out_xxe_ch")

    # UTF-16LE with BOM <!ENTITY in chapter XHTML (must not bypass byte scan)
    xxe_u16_epub = tmp_path / "xxe_u16.epub"
    files_u16 = _sample_epub_files()
    files_u16["OEBPS/Text/ch1.xhtml"] = xxe_payload.replace("utf-8", "utf-16").encode("utf-16")
    _write_epub(xxe_u16_epub, files_u16)
    with pytest.raises(ValueError, match="<!ENTITY"):
        export_html.export_epub_to_html(xxe_u16_epub, tmp_path / "out_xxe_u16")

    # <!ENTITY in container.xml
    xxe_container_epub = tmp_path / "xxe_container.epub"
    files_cnt = _sample_epub_files()
    files_cnt["META-INF/container.xml"] = (
        '<?xml version="1.0"?><!DOCTYPE container [<!ENTITY x "y">]>'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"/>'
    ).encode("utf-8")
    _write_epub(xxe_container_epub, files_cnt)
    with pytest.raises(ValueError, match="<!ENTITY"):
        export_html.export_epub_to_html(xxe_container_epub, tmp_path / "out_xxe_cnt")


def test_export_epub_to_html_preserves_first_language_scopes_duplicate_ids_escapes_and_skips_front_headings(
    tmp_path: Path,
) -> None:
    files = _sample_epub_files()
    # Two <dc:language> tags (en then ru, as written by Linguary EpubExportWriter) and special chars in title
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata>\n"
        '    <dc:identifier id="uid">urn:uuid:9999</dc:identifier>\n'
        '    <dc:title>Cats &amp; "Dogs" &lt;A2&gt;</dc:title>\n'
        "    <dc:language>en</dc:language>\n"
        "    <dc:language>ru</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch2" href="Text/ch2.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="ch1"/>\n'
        '    <itemref idref="ch2"/>\n'
        "  </spine>\n"
        "</package>\n"
    ).encode("utf-8")
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        "<head><title>Chapter 1</title></head>\n"
        '<body><h1>Ch 1 &amp; "Intro" &lt;1&gt;</h1>'
        '<p>Word<a href="#fn1">1</a></p><ol><li id="fn1">Note A</li></ol></body></html>\n'
    ).encode("utf-8")
    # Chapter 2 has <section class="lg-front"><aside class="linguary-previously"><h2>Previously...</h2>
    # and the SAME id="fn1" as Chapter 1, with no h1-h3 outside lg-front -> nav must use <head><title>
    files["OEBPS/Text/ch2.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        "<head><title>Chapter 2: The Letter</title></head>\n"
        '<body><section class="lg-front"><aside class="linguary-previously">'
        "<h2>Previously in Chapter 1</h2><p>Summary.</p></aside></section>"
        '<p>Another<a href="#fn1">1</a></p><ol><li id="fn1">Note B</li></ol></body></html>\n'
    ).encode("utf-8")

    epub_path = tmp_path / "bilingual_meta.epub"
    _write_epub(epub_path, files)
    result = export_html.export_epub_to_html(epub_path, tmp_path / "html_meta")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    # First <dc:language> ("en") preserved instead of overwritten by second ("ru")
    assert '<html lang="en">' in content

    # Special characters escaped in <title>, nav <h1>, and nav item
    assert "<title>Cats &amp; &quot;Dogs&quot; &lt;A2&gt;</title>" in content
    assert '<h1 lang="en">Cats &amp; &quot;Dogs&quot; &lt;A2&gt;</h1>' in content
    assert '<a href="#sec-0" lang="en">Ch 1 &amp; &quot;Intro&quot; &lt;1&gt;</a>' in content
    assert "<A2>" not in content

    # lg-front / linguary-previously heading ignored for nav title -> <head><title> used; aside h2 demoted to h3
    assert '<a href="#sec-1" lang="en">Chapter 2: The Letter</a>' in content
    assert "Previously in Chapter 1</a>" not in content
    assert '<aside class="linguary-previously"><h3>Previously in Chapter 1</h3>' in content

    # Duplicate id="fn1" across chapters scoped uniquely with matching internal links
    all_ids = re.findall(r'\bid="([^"]+)"', content)
    assert len(all_ids) == len(set(all_ids)), f"Duplicate IDs in index.html: {all_ids}"
    assert 'id="sec-0--fn1"' in content and 'href="#sec-0--fn1"' in content
    assert 'id="sec-1--fn1"' in content and 'href="#sec-1--fn1"' in content


def test_export_epub_to_html_nav_titles_consecutive_h1_section_lang_backrefs_and_topbar(
    tmp_path: Path,
) -> None:
    """MR 6A: nav.xhtml title priority, consecutive h1 join, <section lang>, ↩ backrefs, sticky topbar."""
    files = _sample_epub_files()
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata>\n"
        '    <dc:identifier id="uid">urn:uuid:7777</dc:identifier>\n'
        "    <dc:title>Book Title</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "    <dc:language>ru</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        '    <item id="legend" href="linguary/legend.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch2" href="Text/ch2.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="legend"/>\n'
        '    <itemref idref="ch1"/>\n'
        '    <itemref idref="ch2"/>\n'
        "  </spine>\n"
        "</package>\n"
    ).encode("utf-8")
    # nav.xhtml lists ch1 with a fragment entry FIRST, then a fragment-less entry -> fragment-less wins;
    # ch2 is intentionally omitted from nav.xhtml to verify consecutive <h1> joining fallback.
    files["OEBPS/nav.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        "<head><title>Contents</title></head>\n"
        '<body><nav epub:type="toc"><ol>'
        '<li><a href="linguary/legend.xhtml">Как устроена книга (TOC)</a></li>'
        '<li><a href="Text/ch1.xhtml#sub">Subsection Should Lose</a></li>'
        '<li><a href="Text/ch1.xhtml">Chapter One — The Owl</a></li>'
        "</ol></nav></body></html>\n"
    ).encode("utf-8")
    files["OEBPS/linguary/legend.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="ru">\n'
        "<head><title>Legend</title></head>\n"
        "<body><h1>Легенда</h1><p>Описание.</p></body></html>\n"
    ).encode("utf-8")
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        "<head><title>Ch 1 Head</title></head>\n"
        '<body><section epub:type="chapter">'
        "<h1>H1 Overridden By Nav</h1>"
        '<div class="lg-unit"><p class="lg-src">'
        'An owl<a class="lg-ref" href="#ln-1" epub:type="noteref"><sup>1</sup></a> '
        'watched<a href="#ln-2" epub:type="noteref"><sup>2</sup></a> '
        'again<a class="lg-ref" href="#ln-1"><sup>1</sup></a>.</p>'
        '<ol class="lg-notes">'
        '<li id="ln-1"><span class="lg-term">owl</span> — сова</li>'
        '<li id="ln-2">watched — наблюдал</li>'
        "</ol></div>"
        "</section></body></html>\n"
    ).encode("utf-8")
    files["OEBPS/Text/ch2.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        "<head><title>Fallback Head Title</title></head>\n"
        '<body><section>'
        '<div class="lg-unit lg-end"><h1>CHAPTER TWO</h1></div>'
        '<div class="lg-unit lg-end"><h1>THE VANISHING GLASS</h1></div>'
        '<div class="lg-unit lg-end"><p class="lg-src">Nearly ten years had passed.</p></div>'
        "</section></body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "nav_and_ux.epub"
    _write_epub(epub_path, files)
    result = export_html.export_epub_to_html(epub_path, tmp_path / "html_nav_ux")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    # Outer <html lang="en"> preserved; per-section lang propagated onto <section>
    assert '<html lang="en">' in content
    assert re.search(r'<section[^>]*id="sec-0"[^>]*lang="ru"', content)
    assert re.search(r'<section[^>]*id="sec-1"[^>]*lang="en"', content)

    # nav.xhtml titles take top priority (with fragment-less entry winning over fragment entry),
    # and missing nav entry joins consecutive <h1> elements inside <div class="lg-unit">
    assert '<a href="#sec-0" lang="ru" data-lg-ref-target="1">Как устроена книга (TOC)</a>' in content
    assert '<a href="#sec-1" lang="en">Chapter One — The Owl</a>' in content
    assert "Subsection Should Lose" not in content
    assert '<a href="#sec-2" lang="en">CHAPTER TWO: THE VANISHING GLASS</a>' in content

    # No ↩ / .lg-backref anywhere; TOC + return <script> is ALWAYS included even without .lg-tr
    assert "lg-backref" not in content
    assert "↩" not in content
    assert "<script>" in content
    assert "STORAGE_KEY" not in content

    # Sticky topbar alongside preserved <nav class="lg-html-nav"> (`id="top"` on <body> so ↑ scrolls up)
    assert '<body id="top">' in content
    assert '<header class="lg-html-topbar" lang="ru">' in content
    assert '<span class="lg-html-topbar-title" lang="en">Book Title</span>' in content
    assert '<details class="lg-html-toc-menu">' in content
    assert '<summary lang="ru">Содержание</summary>' in content
    assert '<button type="button" class="lg-html-return-btn" lang="ru" hidden>← Вернуться</button>' in content
    assert '<a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>' in content
    assert '<nav class="lg-html-nav" lang="ru" aria-label="Содержание">' in content
    assert content.count("<h1") == 1

    # All IDs in document remain unique
    all_ids = re.findall(r'\bid="([^"]+)"', content)
    assert len(all_ids) == len(set(all_ids)), f"Duplicate IDs: {all_ids}"


def test_export_epub_to_html_blocks_zipslip_in_nav_xhtml(tmp_path: Path) -> None:
    files = _sample_epub_files()
    files["OEBPS/content.opf"] = files["OEBPS/content.opf"].replace(
        b'<item id="css"',
        b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n    <item id="css"',
    )
    files["OEBPS/nav.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<body><nav epub:type="toc"><ol><li><a href="../../../etc/passwd">Evil</a></li></ol></nav>'
        "</body></html>\n"
    ).encode("utf-8")
    epub_path = tmp_path / "nav_zipslip.epub"
    _write_epub(epub_path, files)
    with pytest.raises(ValueError, match="path traversal"):
        export_html.export_epub_to_html(epub_path, tmp_path / "out_nav_zipslip")


def test_export_epub_to_html_mr8_reading_controls_lazy_images_theme_caption_and_lang(
    tmp_path: Path,
) -> None:
    """MR 8: Progressive-enhancement translation toggles, lazy chapter images, theme caption, lang rules."""
    files = _sample_epub_files()
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata>\n"
        '    <dc:identifier id="uid">urn:uuid:mr8-test</dc:identifier>\n'
        "    <dc:title>MR8 Demo</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        '    <item id="img-cover" href="images/cover.jpg" media-type="image/jpeg"/>\n'
        '    <item id="img-owl" href="images/owl.png" media-type="image/png"/>\n'
        '    <item id="cover" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="cover"/>\n'
        '    <itemref idref="ch1"/>\n'
        "  </spine>\n"
        "</package>\n"
    ).encode("utf-8")
    # Even if an older EPUB baked `#555` into linguary.css, wrapper CSS overrides it with theme var.
    files["OEBPS/linguary.css"] = b".lg-illustration-caption { color: #555; }\n"
    files["OEBPS/Text/cover.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        "<head><title>Cover</title><link rel=\"stylesheet\" href=\"../linguary.css\"/></head>\n"
        '<body><section epub:type="cover"><div class="lg-cover">'
        '<img src="../images/cover.jpg" alt="Book Cover"/>'
        "</div></section></body></html>\n"
    ).encode("utf-8")
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        '<head><title>Chapter 1</title><link rel="stylesheet" href="../linguary.css"/></head>\n'
        '<body><section epub:type="chapter">'
        '<div class="lg-unit lg-end">'
        '<h1 lang="en">Chapter One</h1>'
        '<p class="lg-tr lg-heading-tr" lang="ru">Глава первая</p>'
        "</div>"
        '<div class="lg-unit lg-end">'
        '<p class="lg-src" lang="en">An owl sat<a class="lg-ref" href="#ln-1" epub:type="noteref"><sup>1</sup></a>.</p>'
        '<p class="lg-tr" id="keep-tr-id" lang="ru">Сова сидела.</p>'
        '<ol class="lg-notes" lang="ru"><li id="ln-1">owl — сова</li></ol>'
        "</div>"
        '<div class="lg-unit lg-poem lg-end">'
        '<p class="lg-src" lang="en">Line one<br/>Line two</p>'
        '<p class="lg-tr" lang="ru">Строка один<br/>Строка два</p>'
        "</div>"
        '<figure class="lg-illustration">'
        '<img src="../images/owl.png" alt="Сова на фонаре" lang="ru" xml:lang="ru"/>'
        '<figcaption class="lg-illustration-caption" lang="en" xml:lang="en">An owl on a lamppost</figcaption>'
        "</figure>"
        '<figure class="lg-illustration">'
        '<img src="../images/owl.png" alt=""/>'
        '<figcaption class="lg-illustration-caption">Legacy caption</figcaption>'
        "</figure>"
        '<figure class="lg-illustration">'
        '<img src="../images/owl.png" alt="Owl — сова"/>'
        "</figure>"
        '<figure class="lg-illustration">'
        '<img src="../images/owl.png" alt="Замок в горах"/>'
        "</figure>"
        "</section></body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "mr8.epub"
    _write_epub(epub_path, files)
    result = export_html.export_epub_to_html(epub_path, tmp_path / "mr8_html")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    # Progressive enhancement (JS disabled): global toggle is hidden, no per-item buttons exist in static HTML,
    # all .lg-tr elements are visible (not hidden), TOC and footnotes exist without JS; no ↩ / .lg-backref.
    assert 'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>' in content
    assert 'class="lg-tr-toggle"' not in content
    assert re.search(r'<p[^>]*class="lg-tr[^"]*"[^>]*\bhidden\b', content) is None
    assert 'href="#sec-1--ln-1"' in content
    assert "lg-backref" not in content
    assert "↩" not in content
    assert result["assets_count"] == 3
    assert ":focus-visible" in content
    assert "flex-wrap: wrap;" in content and "row-gap: 0.4rem;" in content
    assert "color-mix(in srgb, currentColor 45%, transparent)" in content
    assert "color-mix(in srgb, CanvasText 46%, Canvas)" in content
    assert "color-mix(in srgb, currentColor 65%, transparent)" in content
    assert ".lg-tr-toggle { display: none;" in content
    assert 'html[data-hide-tr="1"] .lg-tr { display: none; }' in content
    assert 'html[data-hide-tr="1"] .lg-tr-toggle { display: block; }' in content
    assert 'html[data-hide-tr="1"] .lg-poem-group.lg-tr-revealed .lg-tr' in content
    assert ".lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 5.5rem; }" in content
    assert "content-visibility: auto; contain-intrinsic-size: auto 1200px;" in content
    assert ".lg-illustration-caption { color: var(--lg-muted); opacity: 1; }" in content
    assert (
        ".lg-tr[hidden], .lg-tr-toggle[hidden], .lg-html-tr-toggle[hidden], "
        ".lg-html-return-btn[hidden] { display: none !important; }"
        in content
    )
    assert stat.S_IMODE(Path(result["index_path"]).stat().st_mode) == 0o644

    # Cover image is NOT lazy-loaded; chapter images ARE lazy-loaded.
    cover_img = re.search(r'<img[^>]*alt="Book Cover"[^>]*>', content)
    assert cover_img is not None
    assert 'loading="lazy"' not in cover_img.group(0)
    assert 'lang="' not in cover_img.group(0)

    # Known Russian alt (explicit & legacy-EPUB fallback) gets lang="ru" + loading="lazy"
    ru_img_1 = re.search(r'<img[^>]*alt="Сова на фонаре"[^>]*>', content)
    assert ru_img_1 is not None
    assert 'loading="lazy"' in ru_img_1.group(0) and 'lang="ru"' in ru_img_1.group(0)
    assert "xml:lang" not in ru_img_1.group(0)

    ru_img_legacy = re.search(r'<img[^>]*alt="Замок в горах"[^>]*>', content)
    assert ru_img_legacy is not None
    assert 'loading="lazy"' in ru_img_legacy.group(0) and 'lang="ru"' in ru_img_legacy.group(0)

    # Empty or ambiguous alt preserves inherited language (no lang attr), still lazy-loaded
    empty_img = re.search(r'<img[^>]*alt=""[^>]*>', content)
    assert empty_img is not None
    assert 'loading="lazy"' in empty_img.group(0) and 'lang="' not in empty_img.group(0)

    ambig_img = re.search(r'<img[^>]*alt="Owl — сова"[^>]*>', content)
    assert ambig_img is not None
    assert 'loading="lazy"' in ambig_img.group(0) and 'lang="' not in ambig_img.group(0)

    # Known caption_en keeps lang="en"; legacy caption keeps inherited language (no lang attr)
    assert '<figcaption class="lg-illustration-caption" lang="en">An owl on a lamppost</figcaption>' in content
    assert '<figcaption class="lg-illustration-caption">Legacy caption</figcaption>' in content


def test_export_html_groups_stanzas_and_keeps_legend_translation_visible(tmp_path: Path) -> None:
    from lxml import html

    files = _sample_epub_files()
    legend = "OEBPS/linguary/legend.xhtml"
    files[legend] = files[legend].replace(
        b"</body>", b'<p class="lg-tr" id="legend-example">Visible example</p></body>'
    )
    chapter = "OEBPS/Text/ch1.xhtml"
    verses = "".join(
        f'<div class="lg-unit lg-poem lg-poem-stanza" id="{name}">'
        f'<p class="lg-src">{name}</p><p class="lg-tr">{name} translation</p></div>'
        for name in ("first", "second")
    )
    files[chapter] = files[chapter].replace(
        b"</section>", f"{verses}</section>".encode("utf-8")
    )

    epub = tmp_path / "stanzas.epub"
    _write_epub(epub, files)
    result = export_html.export_epub_to_html(epub, tmp_path / "stanzas_html")
    tree = html.parse(result["index_path"])
    groups = tree.xpath('//div[@class="lg-stanza-group"]')
    assert len(groups) == 1
    assert [stanza.get("id") for stanza in groups[0]] == ["sec-1--first", "sec-1--second"]
    assert all("lg-poem-stanza" in stanza.get("class").split() for stanza in groups[0])
    examples = tree.xpath(
        '//section[contains(@class, "lg-html-ref-section")]//p[@id="sec-0--legend-example"]'
    )
    assert len(examples) == 1
    assert examples[0].text == "Visible example"
    assert examples[0].get("hidden") is None
    styles = "".join(tree.xpath("//style/text()"))
    assert 'html[data-hide-tr="1"] .lg-html-ref-section .lg-tr { display: block; }' in styles


def test_export_epub_to_html_mr8_viewer_js_runtime(tmp_path: Path) -> None:
    """MR H2: Execute viewer `<script>` in Node: lazy buttons, 1 delegated `<main>` listener, `.lg-poem-group`, `data-hide-tr`, and TOC autoclose."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available in PATH")

    epub_path = tmp_path / "mr8_js.epub"
    _write_epub(epub_path, _sample_epub_files())
    result = export_html.export_epub_to_html(epub_path, tmp_path / "mr8_js_html")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    scripts = re.findall(r"<script>\s*(.*?)\s*</script>", content, re.DOTALL)
    assert len(scripts) == 1
    viewer_js = scripts[0]

    files_no_tr = _sample_epub_files()
    files_no_tr["OEBPS/Text/ch1.xhtml"] = files_no_tr["OEBPS/Text/ch1.xhtml"].replace(
        b'<p class="lg-tr">\xd0\xa1\xd0\xbe\xd0\xb2\xd0\xb0 \xd1\x81\xd0\xb8\xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0 \xd1\x82\xd0\xb8\xd1\x85\xd0\xbe.</p>',
        b"",
    )
    epub_no_tr = tmp_path / "mr8_no_tr_js.epub"
    _write_epub(epub_no_tr, files_no_tr)
    html_no_tr = Path(export_html.export_epub_to_html(epub_no_tr, tmp_path / "mr8_no_tr_html")["index_path"]).read_text(
        encoding="utf-8"
    )
    no_tr_scripts = re.findall(r"<script>\s*(.*?)\s*</script>", html_no_tr, re.DOTALL)
    assert len(no_tr_scripts) == 1
    no_tr_js = no_tr_scripts[0]

    harness = (
        r"""
const assert = require("assert");
class FakeEl {
  constructor(tag, { cls = "", id = "", hidden = false, attrs = {}, text = "", parent = null } = {}) {
    this.tagName = tag.toUpperCase();
    this.className = cls;
    this.id = id;
    this.hidden = hidden;
    this.textContent = text;
    this.lang = attrs.lang || "";
    this.attrs = { ...attrs };
    this.dataset = {};
    this.listeners = {};
    this.children = [];
    this.parentElement = parent;
    this.open = false;
    this.focused = false;
    const self = this;
    this.classList = {
      _tokens: () => self.className.split(/\s+/).filter(Boolean),
      contains: (c) => self.classList._tokens().includes(c),
      add: (c) => {
        const toks = self.classList._tokens();
        if (!toks.includes(c)) self.className = [...toks, c].join(" ");
      },
      remove: (c) => {
        self.className = self.classList._tokens().filter((t) => t !== c).join(" ");
      },
      toggle: (c) => {
        if (self.classList.contains(c)) { self.classList.remove(c); return false; }
        self.classList.add(c); return true;
      },
    };
  }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  before(node) {
    if (!this.parentElement) return;
    node.parentElement = this.parentElement;
    const idx = this.parentElement.children.indexOf(this);
    this.parentElement.children.splice(idx, 0, node);
  }
  contains(node) {
    let cur = node;
    while (cur) { if (cur === this) return true; cur = cur.parentElement; }
    return false;
  }
  matches(sel) {
    if (sel === "a[href]") return this.tagName === "A" && Boolean(this.getAttribute("href"));
    if (sel === "button.lg-tr-toggle") return this.tagName === "BUTTON" && this.classList.contains("lg-tr-toggle");
    if (sel === 'button.lg-tr-toggle[aria-expanded="true"]') {
      return this.tagName === "BUTTON" && this.classList.contains("lg-tr-toggle") && this.getAttribute("aria-expanded") === "true";
    }
    if (sel.startsWith(".")) return this.classList.contains(sel.slice(1));
    return this.tagName === sel.toUpperCase();
  }
  closest(sel) {
    let cur = this;
    while (cur) { if (cur.matches(sel)) return cur; cur = cur.parentElement; }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) { if (ch.matches(sel)) out.push(ch); walk(ch); }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "open") this.open = true; }
  removeAttribute(k) { delete this.attrs[k]; if (k === "open") this.open = false; }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, eventObj = {}) {
    const e = { target: this, ...eventObj };
    let cur = this;
    while (cur) { (cur.listeners[ev] || []).forEach((fn) => fn(e)); cur = cur.parentElement; }
  }
  click() { this.dispatch("click", { target: this }); }
  focus() { this.focused = true; }
}

const viewerCode = """
        + json.dumps(viewer_js)
        + """;
const noTrCode = """
        + json.dumps(no_tr_js)
        + r""";

// 1. Translations viewer: lazy toggle buttons, 1 delegated <main> listener, data-hide-tr="1", .lg-poem-group
{
  const root = new FakeEl("html");
  const header = root.appendChild(new FakeEl("header", { cls: "lg-html-topbar" }));
  const globalBtn = header.appendChild(new FakeEl("button", {
    cls: "lg-html-tr-toggle", hidden: true,
    attrs: { "aria-pressed": "false", lang: "ru" }, text: "Скрыть переводы",
  }));
  const main = root.appendChild(new FakeEl("main"));
  const sec = main.appendChild(new FakeEl("section", { cls: "lg-html-section", id: "sec-1" }));

  const uHeading = sec.appendChild(new FakeEl("div", { cls: "lg-unit" }));
  const trHeading = uHeading.appendChild(new FakeEl("p", { cls: "lg-tr lg-heading-tr" }));
  const uProse = sec.appendChild(new FakeEl("div", { cls: "lg-unit" }));
  const fnLink = uProse.appendChild(new FakeEl("a", { cls: "lg-ref", attrs: { href: "#sec-1--ln-1" } }));
  const trProse = uProse.appendChild(new FakeEl("p", { cls: "lg-tr", id: "sec-1--keep-tr-id" }));
  const poemGroup = sec.appendChild(new FakeEl("div", { cls: "lg-poem-group" }));
  const p1 = poemGroup.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem" }));
  const trPoem1 = p1.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  const p2 = poemGroup.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem" }));
  const trPoem2 = p2.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  const stanzaGroup = sec.appendChild(new FakeEl("div", { cls: "lg-stanza-group" }));
  const stanzas = [stanzaGroup, stanzaGroup, sec].map((host) => {
    const unit = host.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem lg-poem-stanza" }));
    const tr = unit.appendChild(new FakeEl("p", { cls: "lg-tr" }));
    return { unit, tr };
  });
  const legend = main.appendChild(new FakeEl("section", { cls: "lg-html-section lg-html-ref-section" }));
  legend.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  sec.appendChild(new FakeEl("div", { id: "lg-tr-0" }));

  global.document = {
    documentElement: root,
    querySelector: (sel) => root.querySelector(sel),
    querySelectorAll: (sel) => root.querySelectorAll(sel),
    getElementById: (id) => {
      const walk = (n) => {
        if (n.id === id) return n;
        for (const ch of n.children) { const f = walk(ch); if (f) return f; }
        return null;
      };
      return walk(root);
    },
    createElement: (tag) => new FakeEl(tag),
  };

  new Function(viewerCode)();

  assert.strictEqual(globalBtn.hidden, false);
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "false");
  assert.strictEqual(root.dataset.hideTr, undefined);
  assert.strictEqual(root.querySelectorAll(".lg-tr-toggle").length, 0);
  assert.strictEqual((main.listeners.click || []).length, 1);

  globalBtn.click();
  assert.strictEqual(root.dataset.hideTr, "1");
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "true");
  assert.strictEqual(globalBtn.textContent, "Показать переводы");

  const allBtns = root.querySelectorAll(".lg-tr-toggle");
  assert.strictEqual(allBtns.length, 6); // Heading, prose, legacy group, two stanzas, standalone poem
  allBtns.forEach((b) => assert.strictEqual((b.listeners.click || []).length, 0));
  assert.strictEqual(trHeading.id, "lg-tr-3");
  assert.strictEqual(trProse.id, "sec-1--keep-tr-id");
  assert.notStrictEqual(trPoem1.id, "lg-tr-0");

  const poemBtn = poemGroup.children.find((c) => c.classList.contains("lg-poem-tr-toggle"));
  assert.ok(poemBtn);
  assert.strictEqual(poemBtn.textContent, "Показать перевод стиха");
  assert.strictEqual(poemBtn.getAttribute("aria-controls"), `${trPoem1.id} ${trPoem2.id}`);
  assert.strictEqual(p1.querySelectorAll(".lg-tr-toggle").length, 0);

  poemBtn.click();
  assert.strictEqual(poemGroup.classList.contains("lg-tr-revealed"), true);
  assert.strictEqual(poemBtn.getAttribute("aria-expanded"), "true");
  assert.strictEqual(poemBtn.textContent, "Скрыть перевод стиха");

  poemBtn.click();
  assert.strictEqual(poemGroup.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(poemBtn.textContent, "Показать перевод стиха");

  const stanzaBtns = stanzas.map(({ unit, tr }, i) => {
    const button = unit.querySelector(".lg-tr-toggle");
    assert.ok(button);
    const noun = i < 2 ? "куплета" : "стиха";
    assert.strictEqual(button.textContent, `Показать перевод ${noun}`);
    assert.strictEqual(button.getAttribute("aria-controls"), tr.id);
    return button;
  });
  assert.strictEqual(legend.querySelectorAll(".lg-tr-toggle").length, 0);
  stanzaBtns[0].click();
  assert.strictEqual(stanzas[0].tr.classList.contains("lg-tr-revealed"), true);
  assert.strictEqual(stanzas[1].tr.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(stanzaBtns[0].getAttribute("aria-expanded"), "true");
  assert.strictEqual(stanzaBtns[0].textContent, "Скрыть перевод куплета");

  const proseBtn = uProse.querySelector(".lg-tr-toggle");
  proseBtn.click();
  assert.strictEqual(trProse.classList.contains("lg-tr-revealed"), true);
  fnLink.click();
  assert.strictEqual(trProse.classList.contains("lg-tr-revealed"), true);

  globalBtn.click(); // OFF resets revealed
  assert.strictEqual(root.dataset.hideTr, undefined);
  assert.strictEqual(trProse.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(proseBtn.getAttribute("aria-expanded"), "false");
  assert.strictEqual(stanzas[0].tr.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(stanzaBtns[0].textContent, "Показать перевод куплета");

  globalBtn.click(); // ON again does not duplicate buttons
  assert.strictEqual(root.dataset.hideTr, "1");
  assert.strictEqual(root.querySelectorAll(".lg-tr-toggle").length, 6);
}

// 2. Book without translations still runs TOC auto-close & return button script
{
  const root = new FakeEl("html");
  const header = root.appendChild(new FakeEl("header", { cls: "lg-html-topbar" }));
  const tocMenu = header.appendChild(new FakeEl("details", { cls: "lg-html-toc-menu" }));
  const summary = tocMenu.appendChild(new FakeEl("summary", { text: "Содержание" }));
  const ol = tocMenu.appendChild(new FakeEl("ol"));
  const refLink = ol.appendChild(new FakeEl("li")).appendChild(
    new FakeEl("a", { attrs: { href: "#sec-0", "data-lg-ref-target": "1" }, text: "Легенда" })
  );
  const returnBtn = header.appendChild(new FakeEl("button", { cls: "lg-html-return-btn", hidden: true }));
  const docListeners = {};
  const scrollCalls = [];
  global.window = { scrollY: 420, scrollTo: (x, y) => scrollCalls.push([x, y]) };
  global.document = {
    documentElement: root,
    querySelector: (sel) => root.querySelector(sel),
    querySelectorAll: (sel) => root.querySelectorAll(sel),
    addEventListener: (ev, fn) => { (docListeners[ev] ||= []).push(fn); },
  };
  new Function(noTrCode)();

  tocMenu.setAttribute("open", "");
  tocMenu.dispatch("click", { target: refLink });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(returnBtn.hidden, false);
  returnBtn.click();
  assert.deepStrictEqual(scrollCalls, [[0, 420]]);
  assert.strictEqual(returnBtn.hidden, true);

  tocMenu.setAttribute("open", "");
  (docListeners.keydown || []).forEach((fn) => fn({ key: "Escape" }));
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(summary.focused, true);
}

console.log("MR8_JS_OK");
"""
    )
    proc = subprocess.run(  # noqa: S603
        [node_bin, "-e", harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "MR8_JS_OK" in proc.stdout, (
        f"Node JS harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_export_epub_to_html_storage_key_and_localstorage_persistence_and_fallback(
    tmp_path: Path,
) -> None:
    """MR 8: Book-scoped ASCII STORAGE_KEY, localStorage restore/clear across reload, and blocked fallback."""
    files_a = _sample_epub_files()
    epub_a = tmp_path / "book_a.epub"
    _write_epub(epub_a, files_a)
    html_a = Path(export_html.export_epub_to_html(epub_a, tmp_path / "out_a")["index_path"]).read_text(
        encoding="utf-8"
    )

    # Exact HTML attributes remain untouched
    assert '<html lang="en">' in html_a
    assert '<body id="top">' in html_a
    assert 'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>' in html_a

    m_key_a = re.search(r'const STORAGE_KEY = "(lg-html-hide-tr:[0-9a-f]{16})";', html_a)
    assert m_key_a is not None
    key_a = m_key_a.group(1)
    assert key_a.isascii()

    # Changing dc:identifier, title, lang, or filename changes STORAGE_KEY
    epub_renamed = tmp_path / "book_renamed.epub"
    _write_epub(epub_renamed, files_a)
    html_renamed = Path(
        export_html.export_epub_to_html(epub_renamed, tmp_path / "out_renamed")["index_path"]
    ).read_text(encoding="utf-8")
    m_key_renamed = re.search(r'const STORAGE_KEY = "(lg-html-hide-tr:[0-9a-f]{16})";', html_renamed)
    assert m_key_renamed is not None and m_key_renamed.group(1) != key_a

    files_diff_id = _sample_epub_files()
    files_diff_id["OEBPS/content.opf"] = files_diff_id["OEBPS/content.opf"].replace(
        b"11111111-2222-3333-4444-555555555555", b"aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    )
    epub_diff_id = tmp_path / "book_a_diff_id.epub"
    _write_epub(epub_diff_id, files_diff_id)
    html_diff_id = Path(
        export_html.export_epub_to_html(epub_diff_id, tmp_path / "out_diff_id")["index_path"]
    ).read_text(encoding="utf-8")
    m_key_diff_id = re.search(r'const STORAGE_KEY = "(lg-html-hide-tr:[0-9a-f]{16})";', html_diff_id)
    assert m_key_diff_id is not None and m_key_diff_id.group(1) != key_a

    # Without .lg-tr elements, TOC/return <script> is STILL emitted while STORAGE_KEY is omitted
    files_no_tr = _sample_epub_files()
    files_no_tr["OEBPS/Text/ch1.xhtml"] = files_no_tr["OEBPS/Text/ch1.xhtml"].replace(
        b'<p class="lg-tr">\xd0\xa1\xd0\xbe\xd0\xb2\xd0\xb0 \xd1\x81\xd0\xb8\xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0 \xd1\x82\xd0\xb8\xd1\x85\xd0\xbe.</p>',
        b"",
    )
    epub_no_tr = tmp_path / "no_tr.epub"
    _write_epub(epub_no_tr, files_no_tr)
    html_no_tr = Path(
        export_html.export_epub_to_html(epub_no_tr, tmp_path / "out_no_tr")["index_path"]
    ).read_text(encoding="utf-8")
    assert "<script>" in html_no_tr
    assert "STORAGE_KEY" not in html_no_tr

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available in PATH")

    scripts = re.findall(r"<script>\s*(.*?)\s*</script>", html_a, re.DOTALL)
    assert len(scripts) == 1
    viewer_js = scripts[0]

    node_harness = (
        r"""
const assert = require("assert");
class FakeEl {
  constructor(tag, { cls = "", id = "", hidden = false, attrs = {}, text = "" } = {}) {
    this.tagName = tag.toUpperCase();
    this.className = cls;
    this.id = id;
    this.hidden = hidden;
    this.textContent = text;
    this.attrs = { ...attrs };
    this.dataset = {};
    this.listeners = {};
    this.children = [];
    this.parentElement = null;
    const self = this;
    this.classList = {
      contains: (c) => self.className.split(/\s+/).filter(Boolean).includes(c),
      remove: (c) => { self.className = self.className.split(/\s+/).filter((t) => t && t !== c).join(" "); },
    };
  }
  appendChild(ch) { ch.parentElement = this; this.children.push(ch); return ch; }
  before(node) {
    if (!this.parentElement) return;
    node.parentElement = this.parentElement;
    this.parentElement.children.splice(this.parentElement.children.indexOf(this), 0, node);
  }
  matches(sel) {
    if (sel.startsWith(".")) return this.classList.contains(sel.slice(1));
    if (sel === 'button.lg-tr-toggle[aria-expanded="true"]') {
      return this.tagName === "BUTTON" && this.classList.contains("lg-tr-toggle") && this.getAttribute("aria-expanded") === "true";
    }
    return this.tagName === sel.toUpperCase();
  }
  closest(sel) {
    let cur = this;
    while (cur) { if (cur.matches(sel)) return cur; cur = cur.parentElement; }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (c.matches(sel)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  click() { (this.listeners.click || []).forEach((fn) => fn({ target: this })); }
}

function mount(viewerCode) {
  const root = new FakeEl("html");
  const globalBtn = root.appendChild(new FakeEl("button", {
    cls: "lg-html-tr-toggle", hidden: true,
    attrs: { "aria-pressed": "false", lang: "ru" }, text: "Скрыть переводы",
  }));
  const main = root.appendChild(new FakeEl("main"));
  const trs = [main.appendChild(new FakeEl("p", { cls: "lg-tr" })), main.appendChild(new FakeEl("p", { cls: "lg-tr" }))];
  global.document = {
    documentElement: root,
    querySelector: (sel) => root.querySelector(sel),
    querySelectorAll: (sel) => root.querySelectorAll(sel),
    getElementById: (id) => trs.find((el) => el.id === id) || null,
    createElement: (tag) => new FakeEl(tag),
  };
  new Function(viewerCode)();
  return { root, globalBtn, main, trs };
}

const viewerCode = """
        + json.dumps(viewer_js)
        + """;
const expectedKey = """
        + json.dumps(key_a)
        + r""";

// 1. Working localStorage: toggle ON -> persisted -> restored on reload -> toggle OFF -> cleared -> visible on reload
const store = new Map();
global.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => { store.set(k, String(v)); },
  removeItem: (k) => { store.delete(k); },
};

let page = mount(viewerCode);
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.root.dataset.hideTr, undefined);
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 0);
assert.strictEqual(store.size, 0);

page.globalBtn.click();
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.root.dataset.hideTr, "1");
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 2);
assert.strictEqual(store.get(expectedKey), "1");

page = mount(viewerCode); // simulated reload with hide preference saved
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.root.dataset.hideTr, "1");
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 2);

page.globalBtn.click(); // disable hide
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.root.dataset.hideTr, undefined);
assert.strictEqual(store.has(expectedKey), false);

page = mount(viewerCode); // simulated reload after clearing
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.root.dataset.hideTr, undefined);
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 0);

// 2. Throwing localStorage methods (SecurityError / QuotaExceededError) -> graceful in-memory fallback
global.localStorage = {
  getItem: () => { throw new Error("SecurityError"); },
  setItem: () => { throw new Error("QuotaExceededError"); },
  removeItem: () => { throw new Error("SecurityError"); },
};
page = mount(viewerCode);
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
page.globalBtn.click();
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.root.dataset.hideTr, "1");

// 3. Throwing localStorage getter on globalThis (strict file:// / sandboxed iframe) -> still works cleanly
delete global.localStorage;
Object.defineProperty(global, "localStorage", {
  configurable: true,
  get() { throw new Error("Access denied"); },
});
page = mount(viewerCode);
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
page.globalBtn.click();
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.root.dataset.hideTr, "1");

console.log("LOCALSTORAGE_OK");
"""
    )
    proc = subprocess.run(  # noqa: S603
        [node_bin, "-e", node_harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "LOCALSTORAGE_OK" in proc.stdout, (
        f"Node localStorage harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_export_via_cli_resolves_relative_output_dir_against_caller_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR E5: `_export_via_cli` resolves relative `output_dir` against caller CWD before running in `_REPO_ROOT`."""
    caller_dir = tmp_path / "caller_cwd"
    caller_dir.mkdir()
    epub_path = caller_dir / "book.epub"
    _write_epub(epub_path, _sample_epub_files())
    monkeypatch.chdir(caller_dir)

    captured: list[tuple[list[str], str | None]] = []

    def fake_run(cmd, *, cwd=None, env=None, capture_output=False, text=False, check=False):
        captured.append((list(cmd), cwd))
        out_idx = cmd.index("--output-dir") + 1
        out_dir = cmd[out_idx]
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "epub_path": str(epub_path.resolve()),
                    "output_dir": out_dir,
                    "index_path": str(Path(out_dir) / "index.html"),
                    "title": "Adapted Demo Book",
                    "sections_count": 2,
                    "skipped_non_linear": 1,
                    "assets_count": 3,
                    "stylesheets": ["OEBPS/linguary.css"],
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(export_html.subprocess, "run", fake_run)
    res = export_html._export_via_cli("book.epub", Path("rel_html_out"))

    assert len(captured) == 1
    argv, run_cwd = captured[0]
    expected_out = str((caller_dir / "rel_html_out").resolve())
    assert run_cwd == str(export_html._REPO_ROOT)
    assert argv[argv.index("--output-dir") + 1] == expected_out
    assert res["output_dir"] == expected_out


def test_export_html_python_lt_315_skips_core_import_and_uses_cli_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR S1: On Python < 3.15, shim skips `sys.path` edits and `linguary.*` imports and routes to `_export_via_cli`."""
    src_str = str(export_html._SRC_DIR)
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

    mod_name = "test_linguary_export_html_py313"
    spec = importlib.util.spec_from_file_location(mod_name, EXPORT_HTML_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec.loader.exec_module(mod)

    assert mod._core_export_epub_to_html is None
    assert mod._import_core_export_epub_to_html() is None
    assert linguary_imports == []
    assert src_str not in sys.path
    assert sys.path == clean_path

    cli_calls: list[tuple[Path | str, Path | str]] = []

    def fake_via_cli(epub_path: Path | str, output_dir: Path | str) -> dict[str, object]:
        cli_calls.append((epub_path, output_dir))
        return {"index_path": str(Path(output_dir) / "index.html"), "via": "cli"}

    monkeypatch.setattr(mod, "_export_via_cli", fake_via_cli)
    res = mod.export_epub_to_html(tmp_path / "demo.epub", tmp_path / "out")
    assert res == {"index_path": str(tmp_path / "out" / "index.html"), "via": "cli"}
    assert cli_calls == [(tmp_path / "demo.epub", tmp_path / "out")]


@pytest.mark.parametrize("exc_cls", [ImportError, SyntaxError, NameError])
def test_export_html_import_failure_rolls_back_sys_path_and_modules_in_except(
    exc_cls: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR S1: On Python >= 3.15, failed core imports catch ImportError/SyntaxError/NameError and clean up inside `except`."""
    src_str = str(export_html._SRC_DIR)
    clean_path = [p for p in sys.path if p != src_str]
    monkeypatch.setattr(sys, "path", list(clean_path))
    monkeypatch.delitem(sys.modules, "linguary._s1_partial_export", raising=False)

    real_import = builtins.__import__
    attempts = 0

    def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal attempts
        if name == "linguary.composition.system_facade":
            attempts += 1
            sys.modules["linguary._s1_partial_export"] = object()  # type: ignore[assignment]
            raise exc_cls(f"simulated {exc_cls.__name__}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", failing_import)

    assert export_html._import_core_export_epub_to_html() is None
    assert attempts == 2
    assert src_str not in sys.path
    assert "linguary._s1_partial_export" not in sys.modules


def test_export_html_successful_src_import_keeps_src_on_sys_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR S1: Rollback happens strictly in `except` (not `finally`), preserving `src/` on successful load."""
    src_str = str(export_html._SRC_DIR)
    clean_path = [p for p in sys.path if p != src_str]
    monkeypatch.setattr(sys, "path", list(clean_path))

    sentinel_fn = object()

    class _FakeFacade:
        export_epub_to_html = sentinel_fn

    real_import = builtins.__import__
    attempts = 0

    def second_try_succeeds(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal attempts
        if name == "linguary.composition.system_facade":
            attempts += 1
            if attempts == 1:
                raise ModuleNotFoundError("not installed")
            assert src_str in sys.path
            return _FakeFacade
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", second_try_succeeds)

    assert export_html._import_core_export_epub_to_html() is sentinel_fn
    assert attempts == 2
    assert src_str in sys.path



