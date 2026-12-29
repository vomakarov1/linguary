"""Unit, security, accessibility, and JS runtime tests for `linguary.adapters.epub.html_exporter`."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path

import pytest

from linguary.adapters.epub.html_exporter import export_epub_to_html
from linguary.composition import system_facade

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
        '<figure class="lg-illustration"><img src="../images/owl.png" alt="Сова" width="850" height="638"/></figure>'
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


def test_system_facade_reexports_export_epub_to_html() -> None:
    assert system_facade.export_epub_to_html is export_epub_to_html


def test_export_epub_to_html_renders_css_nav_images_anchors_permissions_and_single_h1(
    tmp_path: Path,
) -> None:
    epub_path = tmp_path / "demo.epub"
    _write_epub(epub_path, _sample_epub_files())

    out_dir = tmp_path / "html_out"
    old_umask = os.umask(0o077)
    try:
        result = export_epub_to_html(epub_path, out_dir)
    finally:
        os.umask(old_umask)

    assert result["sections_count"] == 2
    assert result["skipped_non_linear"] == 1
    assert result["title"] == "Adapted Demo Book"
    assert result["stylesheets"] == ["assets/OEBPS/linguary.css"]

    index_path = Path(result["index_path"])
    assert index_path == out_dir.resolve() / "index.html"
    content = index_path.read_text(encoding="utf-8")

    # Atomic 0644 permissions on index.html and every extracted asset even under umask 0077
    assert stat.S_IMODE(index_path.stat().st_mode) == 0o644
    for rel in (
        "assets/OEBPS/linguary.css",
        "assets/OEBPS/images/owl.png",
        "assets/OEBPS/images/cover.jpg",
    ):
        assert stat.S_IMODE((out_dir / rel).stat().st_mode) == 0o644
    assert not list(out_dir.rglob("*.tmp"))

    assert content.startswith("<!DOCTYPE html>")
    assert '<link rel="stylesheet" href="assets/OEBPS/linguary.css">' in content
    assert 'href="#sec-0"' in content and 'id="sec-0"' in content
    assert 'href="#sec-1"' in content and 'id="sec-1"' in content
    assert "Как устроена эта книга" in content
    assert "Chapter 1: The Owl" in content

    # Single <h1> in entire document (book title in nav); chapter <h1> demoted to <h2> AFTER nav extraction
    assert len(re.findall(r"<h1\b", content)) == 1
    assert "<h1>Adapted Demo Book</h1>" in content
    assert "<h2>Как устроена эта книга</h2>" in content
    assert "<h2>Chapter 1: The Owl</h2>" in content
    assert '<a href="#sec-0">Как устроена эта книга</a>' in content
    assert '<a href="#sec-1">Chapter 1: The Owl</a>' in content

    # linear="no" section must be skipped and link to it must not dangle
    assert "NON_LINEAR_SECRET_BODY" not in content
    assert "pronunciation-sources.xhtml" not in content

    # Internal & cross-chapter anchors rewritten to scoped IDs
    assert 'id="sec-1--fn1"' in content
    assert content.count('href="#sec-1--fn1"') == 2

    # Untrusted EPUB scripts stripped cleanly from <main> while preserving trailing text
    main_match = re.search(r"<main>(.*)</main>", content, re.DOTALL)
    assert main_match is not None
    assert "<script" not in main_match.group(1)
    assert "alert(1)" not in content
    assert "Before after" in content

    # Russian controls carry lang="ru"; image dimensions & lazy/lang attributes preserved
    assert '<summary lang="ru">Содержание</summary>' in content
    assert '<a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>' in content
    assert (
        'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>'
        in content
    )
    img_match = re.search(r'<img[^>]*src="assets/OEBPS/images/owl\.png"[^>]*>', content)
    assert img_match is not None
    assert 'loading="lazy"' in img_match.group(0)
    assert 'lang="ru"' in img_match.group(0)
    assert 'width="850"' in img_match.group(0)
    assert 'height="638"' in img_match.group(0)
    assert 'viewBox="0 0 10 10"' in content

    # Every referenced assets/... file exists on disk with exact bytes
    asset_refs = set(re.findall(r'(?:src|href)="(assets/[^"#]+)"', content))
    assert asset_refs == {
        "assets/OEBPS/linguary.css",
        "assets/OEBPS/images/owl.png",
        "assets/OEBPS/images/cover.jpg",
    }
    assert (out_dir / "assets/OEBPS/images/owl.png").read_bytes() == PNG_1X1
    assert (out_dir / "assets/OEBPS/images/cover.jpg").read_bytes() == JPEG_1X1
    assert ".lg-src" in (out_dir / "assets/OEBPS/linguary.css").read_text(encoding="utf-8")


def test_export_epub_to_html_rejects_missing_or_corrupt_archive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        export_epub_to_html(tmp_path / "missing.epub", tmp_path / "out_missing")

    bad_zip = tmp_path / "not_a_zip.epub"
    bad_zip.write_bytes(b"plain text not zip")
    with pytest.raises(ValueError, match="Invalid EPUB archive"):
        export_epub_to_html(bad_zip, tmp_path / "out_bad_zip")

    bad_xml_epub = tmp_path / "bad_xml.epub"
    files = _sample_epub_files()
    files["OEBPS/Text/ch1.xhtml"] = b"<html xmlns='http://www.w3.org/1999/xhtml'><body><p>unclosed"
    _write_epub(bad_xml_epub, files)
    with pytest.raises(ValueError, match="Invalid XML"):
        export_epub_to_html(bad_xml_epub, tmp_path / "out_bad_xml")


def test_export_epub_to_html_blocks_zipslip_entries_and_hrefs(tmp_path: Path) -> None:
    # 1. Raw ZIP traversal entry (`../escape.txt`)
    zipslip_entry_epub = tmp_path / "zipslip_entry.epub"
    files = _sample_epub_files()
    files["../escape.txt"] = b"pwned"
    _write_epub(zipslip_entry_epub, files)
    with pytest.raises(ValueError, match="Unsafe ZIP entry"):
        export_epub_to_html(zipslip_entry_epub, tmp_path / "out_1")
    assert not (tmp_path / "escape.txt").exists()

    # 2. Absolute ZIP entry (`/etc/passwd`)
    abs_entry_epub = tmp_path / "abs_entry.epub"
    files_abs = _sample_epub_files()
    files_abs["/etc/passwd"] = b"root"
    _write_epub(abs_entry_epub, files_abs)
    with pytest.raises(ValueError, match="absolute path"):
        export_epub_to_html(abs_entry_epub, tmp_path / "out_2")

    # 3. Manifest href escaping archive root (`../../evil.css`)
    manifest_escape_epub = tmp_path / "manifest_escape.epub"
    files_man = _sample_epub_files()
    files_man["OEBPS/content.opf"] = files_man["OEBPS/content.opf"].replace(
        b'href="linguary.css"', b'href="../../evil.css"'
    )
    _write_epub(manifest_escape_epub, files_man)
    with pytest.raises(ValueError, match="path traversal"):
        export_epub_to_html(manifest_escape_epub, tmp_path / "out_3")

    # 4. Chapter <img src> escaping archive root (`../../../etc/passwd`)
    img_escape_epub = tmp_path / "img_escape.epub"
    files_img = _sample_epub_files()
    files_img["OEBPS/Text/ch1.xhtml"] = files_img["OEBPS/Text/ch1.xhtml"].replace(
        b'src="../images/owl.png"', b'src="../../../etc/passwd"'
    )
    _write_epub(img_escape_epub, files_img)
    with pytest.raises(ValueError, match="path traversal"):
        export_epub_to_html(img_escape_epub, tmp_path / "out_4")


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
        export_epub_to_html(symlink_epub, tmp_path / "out_symlink")

    # 2. Pre-existing symlink inside output_dir escaping outside output_dir
    clean_epub = tmp_path / "clean.epub"
    _write_epub(clean_epub, base_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    out_dir = tmp_path / "out_escape"
    out_dir.mkdir()
    (out_dir / "assets").symlink_to(outside)

    with pytest.raises(ValueError, match="escaping output_dir"):
        export_epub_to_html(clean_epub, out_dir)
    assert list(outside.iterdir()) == []

    # 3. Pre-existing symlink at output_dir/index.html escaping outside output_dir
    victim = outside / "victim.txt"
    victim.write_text("UNTOUCHED", encoding="utf-8")
    out_idx = tmp_path / "out_idx_escape"
    out_idx.mkdir()
    (out_idx / "index.html").symlink_to(victim)

    with pytest.raises(ValueError, match="escaping output_dir"):
        export_epub_to_html(clean_epub, out_idx)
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
        export_epub_to_html(xxe_ch_epub, tmp_path / "out_xxe_ch")

    # UTF-16LE with BOM <!ENTITY in chapter XHTML (must not bypass byte scan)
    xxe_u16_epub = tmp_path / "xxe_u16.epub"
    files_u16 = _sample_epub_files()
    files_u16["OEBPS/Text/ch1.xhtml"] = xxe_payload.replace("utf-8", "utf-16").encode("utf-16")
    _write_epub(xxe_u16_epub, files_u16)
    with pytest.raises(ValueError, match="<!ENTITY"):
        export_epub_to_html(xxe_u16_epub, tmp_path / "out_xxe_u16")

    # <!ENTITY in container.xml
    xxe_container_epub = tmp_path / "xxe_container.epub"
    files_cnt = _sample_epub_files()
    files_cnt["META-INF/container.xml"] = (
        '<?xml version="1.0"?><!DOCTYPE container [<!ENTITY x "y">]>'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"/>'
    ).encode("utf-8")
    _write_epub(xxe_container_epub, files_cnt)
    with pytest.raises(ValueError, match="<!ENTITY"):
        export_epub_to_html(xxe_container_epub, tmp_path / "out_xxe_cnt")


def test_export_epub_to_html_sanitizes_xss_on_handlers_iframe_style_and_data_html(
    tmp_path: Path,
) -> None:
    """MR E1b: Strip on* handlers, <iframe>, <style>, and data:text/html while keeping safe data:image."""
    files = _sample_epub_files()
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:svg="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" lang="en">\n'
        "<head><title>Chapter 1</title><style>body { color: red; }</style></head>\n"
        '<body onload="alert(0)">'
        '<h1 onclick="alert(1)" ONMOUSEOVER="alert(2)">Chapter 1</h1>'
        '<p class="lg-src" OnFocus="alert(3)">Safe text'
        '<style>body { display: none !important; }</style>'
        ' middle'
        '<iframe src="https://evil.example/frame"><p>frame fallback</p></iframe>'
        " end</p>"
        '<p class="lg-tr">Безопасный текст</p>'
        '<p><a href="data:text/html,&lt;script&gt;alert(4)&lt;/script&gt;">bad link 1</a> '
        '<a HREF="javascript:alert(5)">bad link 2</a> '
        '<a href="https://example.org/ok">good link</a></p>'
        '<object data="data:text/html;base64,PHNjcmlwdD5hbGVydCg2KTwvc2NyaXB0Pg==">obj fallback</object>'
        '<object DATA="da&#9;ta:text/html,&lt;svg/onload=1&gt;">obj tab</object>'
        '<object data="data:application/xhtml+xml,&lt;html/&gt;">obj xhtml</object>'
        '<img src="data:text/html,&lt;script&gt;alert(7)&lt;/script&gt;" onerror="alert(8)" alt="Bad"/>'
        '<img src="../images/owl.png" srcset="data:text/html,evil 1x" alt="Srcset"/>'
        '<img src="data:image/png;base64,iVBORw0KGgo=" alt="Inline PNG"/>'
        '<svg:svg viewBox="0 0 10 10" onload="alert(9)">'
        '<svg:image xlink:href="DATA:TEXT/HTML,evil" width="10" height="10"/>'
        "</svg:svg>"
        '<form action="data:text/html,evil"><button formaction="javascript:alert(10)">Go</button></form>'
        "</body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "untrusted.epub"
    _write_epub(epub_path, files)
    result = export_epub_to_html(epub_path, tmp_path / "out_untrusted")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    main_match = re.search(r"<main>(.*)</main>", content, re.DOTALL)
    assert main_match is not None
    main_html = main_match.group(1)

    # All on* handlers removed regardless of case
    assert not re.search(r"\bon[a-z]+\s*=", main_html, re.IGNORECASE)
    # <iframe> and untrusted <style> removed while preserving trailing text
    assert "<iframe" not in main_html.lower()
    assert "frame fallback" not in main_html
    assert "<style" not in main_html.lower()
    assert "display: none !important" not in main_html
    assert "color: red" not in content
    assert "Safe text middle end" in main_html
    # All data:text/html, data:application/xhtml+xml, and javascript: URIs stripped
    assert "data:text/html" not in main_html.lower()
    assert "application/xhtml+xml" not in main_html.lower()
    assert "javascript:" not in main_html.lower()
    assert "alert(" not in content
    # Benign content, safe https link, safe data:image/png, and SVG viewBox preserved
    assert 'href="https://example.org/ok"' in main_html
    assert 'src="data:image/png;base64,iVBORw0KGgo="' in main_html
    assert 'viewBox="0 0 10 10"' in main_html
    # Wrapper <style> in <head> stays intact
    assert "content-visibility: auto;" in content


def test_export_epub_to_html_preserves_first_language_scopes_duplicate_ids_escapes_and_skips_front_headings(
    tmp_path: Path,
) -> None:
    files = _sample_epub_files()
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
    # Chapter 2 has lg-front + lg-speech-guide headings and no chapter h1-h3 -> nav uses <head><title>
    files["OEBPS/Text/ch2.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        "<head><title>Chapter 2: The Letter</title></head>\n"
        '<body><section class="lg-front"><aside class="linguary-previously">'
        "<h2>Previously in Chapter 1</h2><p>Summary.</p></aside></section>"
        '<section class="lg-speech-guide"><h2>Особенности речи в главе</h2><p>comin’ — coming</p></section>'
        '<p>Another<a href="#fn1">1</a></p><ol><li id="fn1">Note B</li></ol></body></html>\n'
    ).encode("utf-8")

    epub_path = tmp_path / "bilingual_meta.epub"
    _write_epub(epub_path, files)
    result = export_epub_to_html(epub_path, tmp_path / "html_meta")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    assert '<html lang="en">' in content
    assert "<title>Cats &amp; &quot;Dogs&quot; &lt;A2&gt;</title>" in content
    assert "<h1>Cats &amp; &quot;Dogs&quot; &lt;A2&gt;</h1>" in content
    assert len(re.findall(r"<h1\b", content)) == 1
    assert '<a href="#sec-0">Ch 1 &amp; &quot;Intro&quot; &lt;1&gt;</a>' in content
    assert "<A2>" not in content

    # lg-front and lg-speech-guide headings skipped for nav title; <section class="lg-speech-guide"> preserved
    assert '<a href="#sec-1">Chapter 2: The Letter</a>' in content
    assert '<a href="#sec-1">Previously in Chapter 1</a>' not in content
    assert '<a href="#sec-1">Особенности речи в главе</a>' not in content
    assert '<section class="lg-speech-guide"><h2>Особенности речи в главе</h2>' in content

    all_ids = re.findall(r'\bid="([^"]+)"', content)
    assert len(all_ids) == len(set(all_ids)), f"Duplicate IDs in index.html: {all_ids}"
    assert 'id="sec-0--fn1"' in content and 'href="#sec-0--fn1"' in content
    assert 'id="sec-1--fn1"' in content and 'href="#sec-1--fn1"' in content


def test_export_epub_to_html_nav_titles_consecutive_h1_section_lang_backrefs_and_topbar(
    tmp_path: Path,
) -> None:
    """Nav priority, consecutive h1 join BEFORE h1->h2 demotion, <section lang>, ↩ backrefs, topbar."""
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
        "<body><section>"
        '<div class="lg-unit lg-end"><h1>CHAPTER TWO</h1></div>'
        '<div class="lg-unit lg-end"><h1>THE VANISHING GLASS</h1></div>'
        '<div class="lg-unit lg-end"><p class="lg-src">Nearly ten years had passed.</p></div>'
        "</section></body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "nav_and_ux.epub"
    _write_epub(epub_path, files)
    result = export_epub_to_html(epub_path, tmp_path / "html_nav_ux")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    assert '<html lang="en">' in content
    assert re.search(r'<section[^>]*id="sec-0"[^>]*lang="ru"', content)
    assert re.search(r'<section[^>]*id="sec-1"[^>]*lang="en"', content)

    # nav titles preserved AND consecutive <h1> joined before demotion to <h2>
    assert '<a href="#sec-0">Как устроена книга (TOC)</a>' in content
    assert '<a href="#sec-1">Chapter One — The Owl</a>' in content
    assert "Subsection Should Lose" not in content
    assert '<a href="#sec-2">CHAPTER TWO: THE VANISHING GLASS</a>' in content
    assert len(re.findall(r"<h1\b", content)) == 1
    assert "<h1>Book Title</h1>" in content
    assert "<h2>CHAPTER TWO</h2>" in content
    assert "<h2>THE VANISHING GLASS</h2>" in content

    # Zero-JS footnote backrefs ↩ with lang="ru"; no <script> when book has no .lg-tr
    assert "<script" not in content
    assert 'id="ref-1-1"' in content
    assert 'id="ref-1-2"' in content
    assert (
        '<a class="lg-backref" href="#ref-1-1" lang="ru" aria-label="Вернуться к тексту">↩</a></li>'
        in content
    )
    assert (
        '<a class="lg-backref" href="#ref-1-2" lang="ru" aria-label="Вернуться к тексту">↩</a></li>'
        in content
    )
    assert content.count('class="lg-backref"') == 2

    # Sticky topbar & nav
    assert '<body id="top">' in content
    assert '<header class="lg-html-topbar">' in content
    assert '<details class="lg-html-toc-menu">' in content
    assert '<summary lang="ru">Содержание</summary>' in content
    assert '<a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>' in content
    assert '<nav class="lg-html-nav" aria-label="Contents">' in content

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
        export_epub_to_html(epub_path, tmp_path / "out_nav_zipslip")


def test_export_epub_to_html_reading_controls_css_lazy_images_theme_caption_and_lang(
    tmp_path: Path,
) -> None:
    """Progressive enhancement, content-visibility, scroll-margin-top, lazy images, theme caption, lang."""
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
    files["OEBPS/linguary.css"] = b".lg-illustration-caption { color: #555; }\n"
    files["OEBPS/Text/cover.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        '<head><title>Cover</title><link rel="stylesheet" href="../linguary.css"/></head>\n'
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
    result = export_epub_to_html(epub_path, tmp_path / "mr8_html")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    # Progressive enhancement (JS disabled): global toggle is hidden, all .lg-tr visible
    assert (
        'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>'
        in content
    )
    assert 'class="lg-tr-toggle"' not in content
    assert re.search(r'<p[^>]*class="lg-tr[^"]*"[^>]*\bhidden\b', content) is None
    assert 'href="#sec-1--ln-1"' in content
    assert 'class="lg-backref"' in content
    assert ":focus-visible" in content
    assert "flex-wrap: wrap;" in content and "row-gap: 0.4rem;" in content
    assert "color-mix(in srgb, currentColor 45%, transparent)" in content
    assert "color-mix(in srgb, CanvasText 46%, Canvas)" in content
    assert "color-mix(in srgb, currentColor 65%, transparent)" in content
    assert ".lg-tr-toggle { display: block;" in content
    assert "content-visibility: auto; contain-intrinsic-size: auto 1200px;" in content
    assert ".lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 5.5rem; }" in content
    assert (
        "@media (max-width: 40rem) { .lg-html-section, .lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 7rem; } }"
        in content
    )
    assert ".lg-illustration-caption { color: var(--lg-muted); opacity: 1; }" in content
    assert (
        ".lg-tr[hidden], .lg-tr-toggle[hidden], .lg-html-tr-toggle[hidden] { display: none !important; }"
        in content
    )

    # Chapter <h1> demoted to <h2> with lang preserved
    assert '<h2 lang="en">Chapter One</h2>' in content
    assert len(re.findall(r"<h1\b", content)) == 1

    # Cover image is NOT lazy-loaded; chapter images ARE lazy-loaded
    cover_img = re.search(r'<img[^>]*alt="Book Cover"[^>]*>', content)
    assert cover_img is not None
    assert 'loading="lazy"' not in cover_img.group(0)
    assert 'lang="' not in cover_img.group(0)

    ru_img_1 = re.search(r'<img[^>]*alt="Сова на фонаре"[^>]*>', content)
    assert ru_img_1 is not None
    assert 'loading="lazy"' in ru_img_1.group(0) and 'lang="ru"' in ru_img_1.group(0)
    assert "xml:lang" not in ru_img_1.group(0)

    ru_img_legacy = re.search(r'<img[^>]*alt="Замок в горах"[^>]*>', content)
    assert ru_img_legacy is not None
    assert 'loading="lazy"' in ru_img_legacy.group(0) and 'lang="ru"' in ru_img_legacy.group(0)

    empty_img = re.search(r'<img[^>]*alt=""[^>]*>', content)
    assert empty_img is not None
    assert 'loading="lazy"' in empty_img.group(0) and 'lang="' not in empty_img.group(0)

    ambig_img = re.search(r'<img[^>]*alt="Owl — сова"[^>]*>', content)
    assert ambig_img is not None
    assert 'loading="lazy"' in ambig_img.group(0) and 'lang="' not in ambig_img.group(0)

    assert (
        '<figcaption class="lg-illustration-caption" lang="en">An owl on a lamppost</figcaption>'
        in content
    )
    assert '<figcaption class="lg-illustration-caption">Legacy caption</figcaption>' in content


def test_export_epub_to_html_viewer_js_runtime_and_toc_autoclose(tmp_path: Path) -> None:
    """Execute viewer `<script>` in Node: minimal harness (no document.addEventListener), text toggle & TOC autoclose."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available in PATH")

    epub_path = tmp_path / "viewer_js.epub"
    _write_epub(epub_path, _sample_epub_files())
    result = export_epub_to_html(epub_path, tmp_path / "viewer_js_html")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    scripts = re.findall(r"<script>\s*(.*?)\s*</script>", content, re.DOTALL)
    assert len(scripts) == 1
    viewer_js = scripts[0]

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
    this.listeners = {};
    this.beforeInserted = [];
    this.children = [];
    this.parentElement = parent;
    this.open = false;
    this.focused = false;
    this.classList = {
      contains: (c) => this.className.split(/\s+/).filter(Boolean).includes(c),
    };
  }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (sel === "a[href]" && cur.tagName === "A" && cur.getAttribute("href")) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  querySelector(sel) {
    const targetTag = sel.toUpperCase();
    const walk = (node) => {
      for (const ch of node.children) {
        if (ch.tagName === targetTag) return ch;
        const found = walk(ch);
        if (found) return found;
      }
      return null;
    };
    return walk(this);
  }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "open") this.open = true; }
  removeAttribute(k) { delete this.attrs[k]; if (k === "open") this.open = false; }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, eventObj = {}) {
    const e = { target: this, ...eventObj };
    (this.listeners[ev] || []).forEach((fn) => fn(e));
  }
  click() { this.dispatch("click", { target: this }); }
  before(node) { this.beforeInserted.push(node); }
  focus() { this.focused = true; }
}

const viewerCode = """
        + json.dumps(viewer_js)
        + r""";

// Part A: Legacy minimal harness WITHOUT document.addEventListener and WITHOUT .lg-html-toc-menu
{
  const globalBtn = new FakeEl("button", {
    cls: "lg-html-tr-toggle",
    hidden: true,
    attrs: { "aria-pressed": "false", lang: "ru" },
    text: "Скрыть переводы",
  });
  const trHeading = new FakeEl("p", { cls: "lg-tr lg-heading-tr" });
  const trProse = new FakeEl("p", { cls: "lg-tr", id: "sec-1--keep-tr-id" });
  const trPoem = new FakeEl("p", { cls: "lg-tr" });
  const fnLink = new FakeEl("a", { cls: "lg-ref", attrs: { href: "#sec-1--ln-1" } });
  const allTrs = [trHeading, trProse, trPoem];
  const byId = new Map([["sec-1--keep-tr-id", trProse], ["lg-tr-0", new FakeEl("div", { id: "lg-tr-0" })]]);

  global.document = {
    querySelector: (sel) => (sel === ".lg-html-tr-toggle" ? globalBtn : null),
    querySelectorAll: (sel) => (sel === ".lg-tr" ? allTrs : []),
    getElementById: (id) => {
      if (byId.has(id)) return byId.get(id);
      return allTrs.find((el) => el.id === id) || null;
    },
    createElement: (tag) => new FakeEl(tag),
  };

  new Function(viewerCode)();

  // 1. Default state: visible translations, button shown & unpressed with "Скрыть переводы"
  assert.strictEqual(globalBtn.hidden, false);
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "false");
  assert.strictEqual(globalBtn.textContent, "Скрыть переводы");
  const btns = allTrs.map((tr) => {
    assert.strictEqual(tr.hidden, false);
    assert.strictEqual(tr.beforeInserted.length, 1);
    return tr.beforeInserted[0];
  });
  assert.strictEqual(trHeading.id, "lg-tr-1");
  assert.strictEqual(trProse.id, "sec-1--keep-tr-id");
  assert.strictEqual(trPoem.id, "lg-tr-2");
  assert.ok(btns[0].classList.contains("lg-tr-toggle-heading"));
  assert.ok(!btns[1].classList.contains("lg-tr-toggle-heading"));
  btns.forEach((b, i) => {
    assert.strictEqual(b.type, "button");
    assert.strictEqual(b.lang, "ru");
    assert.strictEqual(b.hidden, true);
    assert.strictEqual(b.getAttribute("aria-expanded"), "false");
    assert.strictEqual(b.getAttribute("aria-controls"), allTrs[i].id);
    assert.strictEqual(b.textContent, "Показать перевод");
  });

  // 2. Global hide ON -> globalBtn text toggles to "Показать переводы"
  globalBtn.click();
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "true");
  assert.strictEqual(globalBtn.textContent, "Показать переводы");
  allTrs.forEach((tr) => assert.strictEqual(tr.hidden, true));
  btns.forEach((b) => {
    assert.strictEqual(b.hidden, false);
    assert.strictEqual(b.getAttribute("aria-expanded"), "false");
  });

  // 3. Reveal one paragraph, verify others stay hidden, footnote click has no side effects
  btns[2].click();
  assert.strictEqual(trHeading.hidden, true);
  assert.strictEqual(trProse.hidden, true);
  assert.strictEqual(trPoem.hidden, false);
  assert.strictEqual(btns[2].getAttribute("aria-expanded"), "true");
  assert.strictEqual(btns[2].textContent, "Скрыть перевод");

  fnLink.click();
  assert.strictEqual(trProse.hidden, true);
  assert.strictEqual(trPoem.hidden, false);

  // 4. Collapse single translation
  btns[2].click();
  assert.strictEqual(trPoem.hidden, true);
  assert.strictEqual(btns[2].getAttribute("aria-expanded"), "false");
  assert.strictEqual(btns[2].textContent, "Показать перевод");

  // 5. Reveal locally -> global OFF -> globalBtn returns to "Скрыть переводы" -> global ON resets local reveal
  btns[1].click();
  assert.strictEqual(trProse.hidden, false);
  globalBtn.click();
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "false");
  assert.strictEqual(globalBtn.textContent, "Скрыть переводы");
  allTrs.forEach((tr) => assert.strictEqual(tr.hidden, false));
  btns.forEach((b) => assert.strictEqual(b.hidden, true));

  globalBtn.click();
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "true");
  assert.strictEqual(globalBtn.textContent, "Показать переводы");
  allTrs.forEach((tr) => assert.strictEqual(tr.hidden, true));
  btns.forEach((b) => {
    assert.strictEqual(b.hidden, false);
    assert.strictEqual(b.getAttribute("aria-expanded"), "false");
    assert.strictEqual(b.textContent, "Показать перевод");
  });
}

// Part B: Full harness WITH <details class="lg-html-toc-menu"> and document.addEventListener
{
  const tocMenu = new FakeEl("details", { cls: "lg-html-toc-menu" });
  const summary = tocMenu.appendChild(new FakeEl("summary", { attrs: { lang: "ru" }, text: "Содержание" }));
  const ol = tocMenu.appendChild(new FakeEl("ol"));
  const li = ol.appendChild(new FakeEl("li"));
  const link = li.appendChild(new FakeEl("a", { attrs: { href: "#sec-1" }, text: "Chapter 1" }));
  const linkChild = link.appendChild(new FakeEl("span", { text: "nested" }));
  const outside = new FakeEl("main");

  const globalBtn = new FakeEl("button", {
    cls: "lg-html-tr-toggle",
    hidden: true,
    attrs: { "aria-pressed": "false", lang: "ru" },
    text: "Скрыть переводы",
  });
  const trs = [new FakeEl("p", { cls: "lg-tr" })];
  const docListeners = {};

  global.document = {
    querySelector: (sel) => {
      if (sel === ".lg-html-toc-menu") return tocMenu;
      if (sel === ".lg-html-tr-toggle") return globalBtn;
      return null;
    },
    querySelectorAll: (sel) => (sel === ".lg-tr" ? trs : []),
    getElementById: (id) => trs.find((el) => el.id === id) || null,
    createElement: (tag) => new FakeEl(tag),
    addEventListener: (ev, fn) => { (docListeners[ev] ||= []).push(fn); },
  };
  const emitDoc = (ev, eventObj) => (docListeners[ev] || []).forEach((fn) => fn(eventObj));

  new Function(viewerCode)();

  // Clicking summary or padding inside <details> does NOT close an open menu
  tocMenu.setAttribute("open", "");
  tocMenu.dispatch("click", { target: summary });
  emitDoc("click", { target: summary });
  assert.strictEqual(tocMenu.open, true);
  tocMenu.dispatch("click", { target: ol });
  emitDoc("click", { target: ol });
  assert.strictEqual(tocMenu.open, true);

  // 1. Clicking a TOC link (and nested child inside <a>) closes <details>
  tocMenu.dispatch("click", { target: link });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(tocMenu.getAttribute("open"), null);

  tocMenu.setAttribute("open", "");
  tocMenu.dispatch("click", { target: linkChild });
  assert.strictEqual(tocMenu.open, false);

  // 2. Clicking outside <details> closes it
  tocMenu.setAttribute("open", "");
  emitDoc("click", { target: outside });
  assert.strictEqual(tocMenu.open, false);

  // 3. Escape closes open <details> and focuses <summary>; Escape while closed does NOT focus <summary>
  summary.focused = false;
  emitDoc("keydown", { key: "Escape" });
  assert.strictEqual(summary.focused, false);

  tocMenu.setAttribute("open", "");
  emitDoc("keydown", { key: "Enter" });
  assert.strictEqual(tocMenu.open, true);
  emitDoc("keydown", { key: "Escape" });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(summary.focused, true);
}

console.log("VIEWER_JS_OK");
"""
    )
    proc = subprocess.run(
        [node_bin, "-e", harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "VIEWER_JS_OK" in proc.stdout, (
        f"Node JS harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_export_epub_to_html_storage_key_and_localstorage_persistence_and_fallback(
    tmp_path: Path,
) -> None:
    """Book-scoped ASCII STORAGE_KEY, localStorage restore/clear across reload, and blocked fallback."""
    files_a = _sample_epub_files()
    epub_a = tmp_path / "book_a.epub"
    _write_epub(epub_a, files_a)
    html_a = Path(export_epub_to_html(epub_a, tmp_path / "out_a")["index_path"]).read_text(
        encoding="utf-8"
    )

    assert '<html lang="en">' in html_a
    assert '<body id="top">' in html_a
    assert (
        'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>'
        in html_a
    )

    m_key_a = re.search(r'const STORAGE_KEY = "(lg-html-hide-tr:[0-9a-f]{16})";', html_a)
    assert m_key_a is not None
    key_a = m_key_a.group(1)
    assert key_a.isascii()

    # Changing filename or dc:identifier changes STORAGE_KEY
    epub_renamed = tmp_path / "book_renamed.epub"
    _write_epub(epub_renamed, files_a)
    html_renamed = Path(
        export_epub_to_html(epub_renamed, tmp_path / "out_renamed")["index_path"]
    ).read_text(encoding="utf-8")
    m_key_renamed = re.search(
        r'const STORAGE_KEY = "(lg-html-hide-tr:[0-9a-f]{16})";', html_renamed
    )
    assert m_key_renamed is not None and m_key_renamed.group(1) != key_a

    files_diff_id = _sample_epub_files()
    files_diff_id["OEBPS/content.opf"] = files_diff_id["OEBPS/content.opf"].replace(
        b"11111111-2222-3333-4444-555555555555", b"aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    )
    epub_diff_id = tmp_path / "book_a_diff_id.epub"
    _write_epub(epub_diff_id, files_diff_id)
    html_diff_id = Path(
        export_epub_to_html(epub_diff_id, tmp_path / "out_diff_id")["index_path"]
    ).read_text(encoding="utf-8")
    m_key_diff_id = re.search(
        r'const STORAGE_KEY = "(lg-html-hide-tr:[0-9a-f]{16})";', html_diff_id
    )
    assert m_key_diff_id is not None and m_key_diff_id.group(1) != key_a

    # Without .lg-tr elements, no <script> or STORAGE_KEY is emitted
    files_no_tr = _sample_epub_files()
    files_no_tr["OEBPS/Text/ch1.xhtml"] = files_no_tr["OEBPS/Text/ch1.xhtml"].replace(
        b'<p class="lg-tr">\xd0\xa1\xd0\xbe\xd0\xb2\xd0\xb0 \xd1\x81\xd0\xb8\xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0 \xd1\x82\xd0\xb8\xd1\x85\xd0\xbe.</p>',
        b"",
    )
    epub_no_tr = tmp_path / "no_tr.epub"
    _write_epub(epub_no_tr, files_no_tr)
    html_no_tr = Path(
        export_epub_to_html(epub_no_tr, tmp_path / "out_no_tr")["index_path"]
    ).read_text(encoding="utf-8")
    assert "<script" not in html_no_tr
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
    this.listeners = {};
    this.beforeInserted = [];
    this.classList = {
      contains: (c) => this.className.split(/\s+/).filter(Boolean).includes(c),
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  click() { (this.listeners.click || []).forEach((fn) => fn({ target: this })); }
  before(node) { this.beforeInserted.push(node); }
}

function mount(viewerCode) {
  const globalBtn = new FakeEl("button", {
    cls: "lg-html-tr-toggle", hidden: true,
    attrs: { "aria-pressed": "false", lang: "ru" }, text: "Скрыть переводы",
  });
  const trs = [new FakeEl("p", { cls: "lg-tr" }), new FakeEl("p", { cls: "lg-tr" })];
  global.document = {
    querySelector: (sel) => (sel === ".lg-html-tr-toggle" ? globalBtn : null),
    querySelectorAll: (sel) => (sel === ".lg-tr" ? trs : []),
    getElementById: (id) => trs.find((el) => el.id === id) || null,
    createElement: (tag) => new FakeEl(tag),
  };
  new Function(viewerCode)();
  return { globalBtn, trs, btns: trs.map((t) => t.beforeInserted[0]) };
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
assert.strictEqual(page.globalBtn.textContent, "Скрыть переводы");
assert.strictEqual(store.size, 0);

page.globalBtn.click();
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
assert.strictEqual(store.get(expectedKey), "1");

page = mount(viewerCode); // simulated reload with hide preference saved
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
page.trs.forEach((t) => assert.strictEqual(t.hidden, true));
page.btns.forEach((b) => assert.strictEqual(b.hidden, false));

page.globalBtn.click(); // disable hide
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.globalBtn.textContent, "Скрыть переводы");
assert.strictEqual(store.has(expectedKey), false);

page = mount(viewerCode); // simulated reload after clearing
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.globalBtn.textContent, "Скрыть переводы");
page.trs.forEach((t) => assert.strictEqual(t.hidden, false));
page.btns.forEach((b) => assert.strictEqual(b.hidden, true));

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
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
page.trs.forEach((t) => assert.strictEqual(t.hidden, true));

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
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");

console.log("LOCALSTORAGE_OK");
"""
    )
    proc = subprocess.run(
        [node_bin, "-e", node_harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "LOCALSTORAGE_OK" in proc.stdout, (
        f"Node localStorage harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
