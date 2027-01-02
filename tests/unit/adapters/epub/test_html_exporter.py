"""Unit, security, accessibility, and JS runtime tests for `linguary.adapters.epub.html_exporter`."""

from __future__ import annotations

import base64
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
    assert result["stylesheets"] == ["OEBPS/linguary.css"]
    assert result["assets_count"] == 3

    index_path = Path(result["index_path"])
    assert index_path == out_dir.resolve() / "index.html"
    content = index_path.read_text(encoding="utf-8")

    # Single self-contained index.html with 0644 permissions and NO assets/ directory on disk
    assert stat.S_IMODE(index_path.stat().st_mode) == 0o644
    assert list(out_dir.iterdir()) == [index_path]
    assert not (out_dir / "assets").exists()
    assert not list(out_dir.rglob("*.tmp"))

    assert content.startswith("<!DOCTYPE html>")
    assert '<link rel="stylesheet"' not in content
    assert "assets/" not in content
    # EPUB CSS is inlined in <style> BEFORE wrapper <style>
    epub_css_pos = content.find(".lg-src { font-weight: 400; }")
    wrapper_css_pos = content.find("content-visibility: auto;")
    assert 0 < epub_css_pos < wrapper_css_pos
    assert 'href="#sec-0"' in content and 'id="sec-0"' in content
    assert 'href="#sec-1"' in content and 'id="sec-1"' in content
    assert "Как устроена эта книга" in content
    assert "Chapter 1: The Owl" in content

    # Single <h1> in entire document (book title in nav); chapter <h1> demoted to <h2> AFTER nav extraction
    assert len(re.findall(r"<h1\b", content)) == 1
    assert '<h1 lang="en">Adapted Demo Book</h1>' in content
    assert "<h2>Как устроена эта книга</h2>" in content
    assert "<h2>Chapter 1: The Owl</h2>" in content
    assert '<a href="#sec-0" lang="ru" data-lg-ref-target="1">Как устроена эта книга</a>' in content
    assert '<a href="#sec-1" lang="en">Chapter 1: The Owl</a>' in content

    # linear="no" section must be skipped and link to it must not dangle
    assert "NON_LINEAR_SECRET_BODY" not in content
    assert "pronunciation-sources.xhtml" not in content

    # Internal & cross-chapter anchors rewritten to scoped IDs; no ↩ backrefs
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

    # Russian controls carry lang="ru"; image dimensions & lazy/lang attributes preserved
    assert '<header class="lg-html-topbar" lang="ru">' in content
    assert '<span class="lg-html-topbar-title" lang="en">Adapted Demo Book</span>' in content
    assert '<nav class="lg-html-nav" lang="ru" aria-label="Содержание">' in content
    assert '<summary lang="ru">Содержание</summary>' in content
    assert '<button type="button" class="lg-html-return-btn" lang="ru" hidden>← Вернуться</button>' in content
    assert '<a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>' in content
    assert (
        'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>'
        in content
    )
    png_b64 = base64.b64encode(PNG_1X1).decode("ascii")
    jpg_b64 = base64.b64encode(JPEG_1X1).decode("ascii")
    png_data_uri = f"data:image/png;base64,{png_b64}"
    jpg_data_uri = f"data:image/jpeg;base64,{jpg_b64}"
    img_match = re.search(r'<img[^>]*src="' + re.escape(png_data_uri) + r'"[^>]*>', content)
    assert img_match is not None
    assert 'loading="lazy"' in img_match.group(0)
    assert 'lang="ru"' in img_match.group(0)
    assert 'width="850"' in img_match.group(0)
    assert 'height="638"' in img_match.group(0)
    assert 'viewBox="0 0 10 10"' in content
    assert f'href="{jpg_data_uri}"' in content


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

    # 2. No assets/ subdirectory is created; pre-existing assets symlink is untouched and external dir stays empty
    clean_epub = tmp_path / "clean.epub"
    _write_epub(clean_epub, base_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    out_dir = tmp_path / "out_escape"
    out_dir.mkdir()
    (out_dir / "assets").symlink_to(outside)

    res = export_epub_to_html(clean_epub, out_dir)
    assert Path(res["index_path"]).is_file()
    assert list(outside.iterdir()) == []
    fresh_out = tmp_path / "fresh_single_file"
    export_epub_to_html(clean_epub, fresh_out)
    assert not (fresh_out / "assets").exists()
    assert [p.name for p in fresh_out.iterdir()] == ["index.html"]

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
    assert '<h1 lang="en">Cats &amp; &quot;Dogs&quot; &lt;A2&gt;</h1>' in content
    assert len(re.findall(r"<h1\b", content)) == 1
    assert '<a href="#sec-0" lang="en">Ch 1 &amp; &quot;Intro&quot; &lt;1&gt;</a>' in content
    assert "<A2>" not in content

    # lg-front and lg-speech-guide headings skipped for nav title;
    # aside.linguary-previously h2 demoted to h3 while <section class="lg-speech-guide"><h2> preserved
    assert '<a href="#sec-1" lang="en">Chapter 2: The Letter</a>' in content
    assert "Previously in Chapter 1</a>" not in content
    assert "Особенности речи в главе</a>" not in content
    assert '<aside class="linguary-previously"><h3>Previously in Chapter 1</h3>' in content
    assert '<section class="lg-speech-guide"><h2>Особенности речи в главе</h2>' in content

    all_ids = re.findall(r'\bid="([^"]+)"', content)
    assert len(all_ids) == len(set(all_ids)), f"Duplicate IDs in index.html: {all_ids}"
    assert 'id="sec-0--fn1"' in content and 'href="#sec-0--fn1"' in content
    assert 'id="sec-1--fn1"' in content and 'href="#sec-1--fn1"' in content


def test_export_epub_to_html_nav_titles_consecutive_h1_section_lang_no_backrefs_and_topbar(
    tmp_path: Path,
) -> None:
    """Nav priority, consecutive h1 join BEFORE h1->h2 demotion, <section lang>, no ↩ backrefs, topbar & TOC script."""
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
    assert '<a href="#sec-0" lang="ru" data-lg-ref-target="1">Как устроена книга (TOC)</a>' in content
    assert '<a href="#sec-1" lang="en">Chapter One — The Owl</a>' in content
    assert "Subsection Should Lose" not in content
    assert '<a href="#sec-2" lang="en">CHAPTER TWO: THE VANISHING GLASS</a>' in content
    assert len(re.findall(r"<h1\b", content)) == 1
    assert '<h1 lang="en">Book Title</h1>' in content
    assert "<h2>CHAPTER TWO</h2>" in content
    assert "<h2>THE VANISHING GLASS</h2>" in content

    # No ↩ / .lg-backref anywhere; TOC + return <script> is ALWAYS included even without .lg-tr
    assert "lg-backref" not in content
    assert "↩" not in content
    assert "<script>" in content
    assert "STORAGE_KEY" not in content
    assert "lg-html-tr-toggle" not in content.split("</style>")[-1]

    # Sticky topbar & localized nav
    assert '<body id="top">' in content
    assert '<header class="lg-html-topbar" lang="ru">' in content
    assert '<span class="lg-html-topbar-title" lang="en">Book Title</span>' in content
    assert '<details class="lg-html-toc-menu">' in content
    assert '<summary lang="ru">Содержание</summary>' in content
    assert '<button type="button" class="lg-html-return-btn" lang="ru" hidden>← Вернуться</button>' in content
    assert '<a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>' in content
    assert '<nav class="lg-html-nav" lang="ru" aria-label="Содержание">' in content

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

    # Progressive enhancement (JS disabled): global toggle is hidden, all .lg-tr visible, 0 pre-rendered buttons
    assert (
        'class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>Скрыть переводы</button>'
        in content
    )
    assert 'class="lg-tr-toggle"' not in content
    assert re.search(r'<p[^>]*class="lg-tr[^"]*"[^>]*\bhidden\b', content) is None
    assert 'href="#sec-1--ln-1"' in content
    assert "lg-backref" not in content
    assert "↩" not in content
    # Repeated owl.png cached once: 1 CSS + 1 cover.jpg + 1 owl.png = 3 unique embedded assets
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
    assert "content-visibility: auto; contain-intrinsic-size: auto 1200px;" in content
    assert ".lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 5.5rem; }" in content
    assert (
        "@media (max-width: 40rem) { .lg-html-section, .lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 7rem; } }"
        in content
    )
    assert ".lg-illustration-caption { color: var(--lg-muted); opacity: 1; }" in content
    assert (
        ".lg-tr[hidden], .lg-tr-toggle[hidden], .lg-html-tr-toggle[hidden], "
        ".lg-html-return-btn[hidden] { display: none !important; }"
        in content
    )

    assert content.count('>Chapter One <span lang="ru">Глава первая</span></a>') == 2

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
    """Execute viewer `<script>` in Node: lazy buttons, 1 delegated `<main>` listener, `.lg-poem-group`, TOC autoclose (even without translations), and return button."""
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

    # Also build an EPUB with NO translations to test TOC auto-close & return button with has_translations=False
    files_no_tr = _sample_epub_files()
    files_no_tr["OEBPS/Text/ch1.xhtml"] = files_no_tr["OEBPS/Text/ch1.xhtml"].replace(
        b'<p class="lg-tr">\xd0\xa1\xd0\xbe\xd0\xb2\xd0\xb0 \xd1\x81\xd0\xb8\xd0\xb4\xd0\xb5\xd0\xbb\xd0\xb0 \xd1\x82\xd0\xb8\xd1\x85\xd0\xbe.</p>',
        b"",
    )
    epub_no_tr = tmp_path / "viewer_no_tr.epub"
    _write_epub(epub_no_tr, files_no_tr)
    html_no_tr = Path(export_epub_to_html(epub_no_tr, tmp_path / "viewer_no_tr_html")["index_path"]).read_text(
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
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }
  matches(sel) {
    if (sel.includes(",")) return sel.split(",").some(s => this.matches(s.trim()));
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
    while (cur) {
      if (cur.matches(sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (ch.matches(sel)) out.push(ch);
        walk(ch);
      }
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
    while (cur) {
      (cur.listeners[ev] || []).forEach((fn) => fn(e));
      cur = cur.parentElement;
    }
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

// Part A: Lazy button creation, CSS data-hide-tr="1", 1 delegated <main> listener, .lg-poem-group & standalone .lg-tr
{
  const root = new FakeEl("html");
  const header = root.appendChild(new FakeEl("header", { cls: "lg-html-topbar" }));
  const globalBtn = header.appendChild(new FakeEl("button", {
    cls: "lg-html-tr-toggle", hidden: true,
    attrs: { "aria-pressed": "false", lang: "ru" }, text: "Скрыть переводы",
  }));
  const main = root.appendChild(new FakeEl("main"));
  const sec = main.appendChild(new FakeEl("section", { cls: "lg-html-section", id: "sec-1" }));

  // 1. Heading unit
  const uHeading = sec.appendChild(new FakeEl("div", { cls: "lg-unit" }));
  const trHeading = uHeading.appendChild(new FakeEl("p", { cls: "lg-tr lg-heading-tr" }));
  // 2. Prose unit with existing id + footnote link
  const uProse = sec.appendChild(new FakeEl("div", { cls: "lg-unit" }));
  const fnLink = uProse.appendChild(new FakeEl("a", { cls: "lg-ref", attrs: { href: "#sec-1--ln-1" } }));
  const trProse = uProse.appendChild(new FakeEl("p", { cls: "lg-tr", id: "sec-1--keep-tr-id" }));
  // 3. Standalone <p class="lg-tr"> NOT wrapped in .lg-unit
  const trStandalone = sec.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  // 4. Poem group with 2 translated lines
  const poemGroup = sec.appendChild(new FakeEl("div", { cls: "lg-poem-group" }));
  const p1 = poemGroup.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem" }));
  const trPoem1 = p1.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  const p2 = poemGroup.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem" }));
  const trPoem2 = p2.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  // 5. Poem group with 0 translations (must NOT receive a button)
  const emptyPoemGroup = sec.appendChild(new FakeEl("div", { cls: "lg-poem-group" }));
  emptyPoemGroup.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem" }));
  const stanzaGroup = sec.appendChild(new FakeEl("div", { cls: "lg-stanza-group" }));
  const stanzas = [stanzaGroup, stanzaGroup, sec].map((host) => {
    const unit = host.appendChild(new FakeEl("div", { cls: "lg-unit lg-poem lg-poem-stanza" }));
    const source = unit.appendChild(new FakeEl("p", { cls: "lg-src" }));
    const tr = unit.appendChild(new FakeEl("p", { cls: "lg-tr" }));
    const notes = unit.appendChild(new FakeEl("ol", { cls: "lg-notes" }));
    return { unit, source, tr, notes };
  });
  const legend = main.appendChild(new FakeEl("section", { cls: "lg-html-section lg-html-ref-section" }));
  const legendPoem = legend.appendChild(new FakeEl("div", { cls: "lg-poem-group" }));
  legendPoem.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  legend.appendChild(new FakeEl("p", { cls: "lg-tr" }));
  // Existing id collision guard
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

  // Default state: global button visible, ZERO .lg-tr-toggle buttons created lazily yet, data-hide-tr unset!
  assert.strictEqual(globalBtn.hidden, false);
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "false");
  assert.strictEqual(globalBtn.textContent, "Скрыть переводы");
  assert.strictEqual(root.dataset.hideTr, undefined);
  assert.strictEqual(root.querySelectorAll(".lg-tr-toggle").length, 0);
  // Exactly 1 delegated click listener on <main>
  assert.strictEqual((main.listeners.click || []).length, 1);

  // First click ON -> lazily creates buttons ONCE + sets data-hide-tr="1"
  globalBtn.click();
  assert.strictEqual(root.dataset.hideTr, "1");
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "true");
  assert.strictEqual(globalBtn.textContent, "Показать переводы");

  const allBtns = root.querySelectorAll(".lg-tr-toggle");
  // Heading, prose, standalone translation, legacy poem group, two stanzas, and one ungrouped poem.
  assert.strictEqual(legend.querySelectorAll(".lg-tr-toggle").length, 0);
  assert.strictEqual(allBtns.length, 7);
  // ZERO per-button click listeners (all handled by 1 delegated listener on <main>)
  allBtns.forEach((b) => assert.strictEqual((b.listeners.click || []).length, 0));

  const poemBtns = poemGroup.children.filter((c) => c.classList.contains("lg-poem-tr-toggle"));
  assert.strictEqual(poemBtns.length, 1);
  assert.strictEqual(poemBtns[0].textContent, "Показать перевод стиха");
  assert.strictEqual(poemBtns[0].getAttribute("aria-expanded"), "false");
  assert.strictEqual(poemBtns[0].getAttribute("aria-controls"), `${trPoem1.id} ${trPoem2.id}`);
  assert.strictEqual(p1.querySelectorAll(".lg-tr-toggle").length, 0);
  assert.strictEqual(p2.querySelectorAll(".lg-tr-toggle").length, 0);
  assert.strictEqual(emptyPoemGroup.querySelectorAll(".lg-tr-toggle").length, 0);

  // ID preservation & collision avoidance (lg-tr-0 skipped)
  assert.strictEqual(trProse.id, "sec-1--keep-tr-id");
  assert.notStrictEqual(trPoem1.id, "lg-tr-0");
  assert.notStrictEqual(trHeading.id, "lg-tr-0");

  const headingBtn = uHeading.querySelector(".lg-tr-toggle");
  const proseBtn = uProse.querySelector(".lg-tr-toggle");
  const standaloneBtn = sec.children[sec.children.indexOf(trStandalone) - 1];
  assert.ok(headingBtn.classList.contains("lg-tr-toggle-heading"));
  assert.ok(!proseBtn.classList.contains("lg-tr-toggle-heading"));
  assert.strictEqual(standaloneBtn.getAttribute("aria-controls"), trStandalone.id);

  // Reveal poem group via delegated click -> toggles .lg-tr-revealed on .lg-poem-group
  poemBtns[0].click();
  assert.strictEqual(poemGroup.classList.contains("lg-tr-revealed"), true);
  assert.strictEqual(poemBtns[0].getAttribute("aria-expanded"), "true");
  assert.strictEqual(poemBtns[0].textContent, "Скрыть перевод стиха");

  // Collapse poem group
  poemBtns[0].click();
  assert.strictEqual(poemGroup.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(poemBtns[0].getAttribute("aria-expanded"), "false");
  assert.strictEqual(poemBtns[0].textContent, "Показать перевод стиха");

  // Reveal standalone <p class="lg-tr"> (no .lg-unit) & wrapped prose unit; footnote click has no side effect
  standaloneBtn.click();
  assert.strictEqual(trStandalone.classList.contains("lg-tr-revealed"), true);
  assert.strictEqual(standaloneBtn.getAttribute("aria-expanded"), "true");
  assert.strictEqual(standaloneBtn.textContent, "Скрыть перевод");

  proseBtn.click();
  assert.strictEqual(trProse.classList.contains("lg-tr-revealed"), true);
  fnLink.click();
  assert.strictEqual(trProse.classList.contains("lg-tr-revealed"), true);

  const stanzaBtns = stanzas.map(({ unit, source, tr, notes }, idx) => {
    const btn = unit.querySelector(".lg-tr-toggle");
    const suffix = idx < 2 ? "куплета" : "стиха";
    assert.ok(btn.classList.contains(idx < 2 ? "lg-stanza-tr-toggle" : "lg-single-poem-tr-toggle"));
    assert.deepStrictEqual(unit.children, [source, btn, tr, notes]);
    assert.strictEqual(btn.getAttribute("aria-controls"), tr.id);
    assert.strictEqual(btn.textContent, `Показать перевод ${suffix}`);
    btn.click();
    assert.strictEqual(tr.classList.contains("lg-tr-revealed"), true);
    assert.strictEqual(btn.getAttribute("aria-expanded"), "true");
    assert.strictEqual(btn.textContent, `Скрыть перевод ${suffix}`);
    if (idx === 0) assert.strictEqual(stanzas[1].tr.classList.contains("lg-tr-revealed"), false);
    return btn;
  });
  stanzaBtns[1].click();
  assert.strictEqual(stanzas[0].tr.classList.contains("lg-tr-revealed"), true);
  assert.strictEqual(stanzas[1].tr.classList.contains("lg-tr-revealed"), false);

  // Global OFF clears data-hide-tr and resets revealed state; second global ON does NOT duplicate buttons!
  globalBtn.click();
  assert.strictEqual(root.dataset.hideTr, undefined);
  assert.strictEqual(globalBtn.getAttribute("aria-pressed"), "false");
  assert.strictEqual(trProse.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(trStandalone.classList.contains("lg-tr-revealed"), false);
  assert.strictEqual(proseBtn.getAttribute("aria-expanded"), "false");
  assert.strictEqual(proseBtn.textContent, "Показать перевод");

  globalBtn.click();
  assert.strictEqual(root.dataset.hideTr, "1");
  assert.strictEqual(root.querySelectorAll(".lg-tr-toggle").length, 7);
  stanzaBtns.forEach((btn, idx) => {
    assert.strictEqual(stanzas[idx].tr.classList.contains("lg-tr-revealed"), false);
    assert.strictEqual(btn.getAttribute("aria-expanded"), "false");
    assert.strictEqual(btn.textContent, idx < 2 ? "Показать перевод куплета" : "Показать перевод стиха");
  });
}

// Part B: TOC autoclose & "← Вернуться" button on a book WITH has_translations=False (no .lg-tr!)
{
  const root = new FakeEl("html");
  const header = root.appendChild(new FakeEl("header", { cls: "lg-html-topbar" }));
  const tocMenu = header.appendChild(new FakeEl("details", { cls: "lg-html-toc-menu" }));
  const summary = tocMenu.appendChild(new FakeEl("summary", { attrs: { lang: "ru" }, text: "Содержание" }));
  const ol = tocMenu.appendChild(new FakeEl("ol"));
  const refIpaLink = ol.appendChild(new FakeEl("li")).appendChild(
    new FakeEl("a", { attrs: { href: "#sec-1", "data-lg-ref-target": "1" }, text: "Ключ к транскрипции" })
  );
  const refLegendLink = ol.appendChild(new FakeEl("li")).appendChild(
    new FakeEl("a", { attrs: { href: "#sec-0", "data-lg-ref-target": "1" }, text: "Как устроена эта книга" })
  );
  const refLegendChild = refLegendLink.appendChild(new FakeEl("span", { text: "nested" }));
  const chLink = ol.appendChild(new FakeEl("li")).appendChild(
    new FakeEl("a", { attrs: { href: "#sec-2" }, text: "Chapter 1" })
  );
  const returnBtn = header.appendChild(new FakeEl("button", {
    cls: "lg-html-return-btn", hidden: true, attrs: { lang: "ru" }, text: "← Вернуться",
  }));
  const nav = root.appendChild(new FakeEl("nav", { cls: "lg-html-nav" }));
  const navRefLink = nav.appendChild(new FakeEl("a", { attrs: { href: "#sec-0", "data-lg-ref-target": "1" } }));
  const outside = root.appendChild(new FakeEl("main"));
  const chapter = outside.appendChild(new FakeEl("section", { cls: "lg-html-section", id: "sec-2" }));
  const ipa = outside.appendChild(new FakeEl("section", { cls: "lg-html-section lg-html-ref-section", id: "sec-1" }));
  const legend = outside.appendChild(new FakeEl("section", { cls: ipa.className, id: "sec-0" }));
  const intro = legend.appendChild(new FakeEl("h2", { id: "sec-0--intro" }));
  const introLink = ipa.appendChild(new FakeEl("a", { attrs: { href: "#sec-0--intro" } }));
  const next = outside.appendChild(new FakeEl("section", { cls: "lg-html-section", id: "sec-3" }));
  next.getBoundingClientRect = () => ({ top: 1000, bottom: 2000 });
  legend.getBoundingClientRect = ipa.getBoundingClientRect = () => ({ top: -900, bottom: -100 });
  header.getBoundingClientRect = () => ({ bottom: 60 });
  chapter.getBoundingClientRect = () => ({ top: 0, bottom: 900 });
  const docListeners = {};

  const location = { hash: "#sec-2" };
  let scrollY = 1250;
  const scrollCalls = [];
  global.window = {
    get scrollY() { return scrollY; },
    innerHeight: 700,
    location,
    history: { replaceState: (_, __, hash) => { location.hash = hash; } },
    addEventListener: (ev, fn) => { (docListeners[ev] ||= []).push(fn); },
    scrollTo: (x, y) => { scrollCalls.push([x, y]); scrollY = y; },
  };
  global.document = {
    documentElement: root,
    querySelector: (sel) => root.querySelector(sel),
    querySelectorAll: (sel) => root.querySelectorAll(sel),
    getElementById: id => [chapter, ipa, legend, intro].find(el => el.id === id),
    addEventListener: (ev, fn) => { (docListeners[ev] ||= []).push(fn); },
  };
  const emitDoc = (ev, eventObj) => (docListeners[ev] || []).forEach((fn) => fn(eventObj));

  new Function(noTrCode)();

  // 1. Clicking summary/padding inside <details> does NOT close menu
  tocMenu.setAttribute("open", "");
  tocMenu.dispatch("click", { target: summary });
  emitDoc("click", { target: summary });
  assert.strictEqual(tocMenu.open, true);
  assert.strictEqual(returnBtn.hidden, true);

  // 2. Clicking reference link (ipa-key) from <details> saves scrollY=1250, shows returnBtn, closes <details>
  tocMenu.dispatch("click", { target: refIpaLink });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(returnBtn.hidden, false);

  // 3. Navigating ipa-key -> legend (nested child inside <a>) at scrollY=120 MUST NOT overwrite savedScrollY=1250
  scrollY = 120;
  tocMenu.setAttribute("open", "");
  tocMenu.dispatch("click", { target: refLegendChild });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(returnBtn.hidden, false);

  // 4. Clicking "← Вернуться" scrolls back to 1250, hides button, resets state
  returnBtn.click();
  assert.deepStrictEqual(scrollCalls, [[0, 1250]]);
  assert.strictEqual(returnBtn.hidden, true);

  // 5. Clicking ref link from <nav> at scrollY=0 (falsy 0 must still be saved!) -> clicking chapter resets & hides button
  scrollY = 0;
  nav.dispatch("click", { target: navRefLink });
  assert.strictEqual(returnBtn.hidden, false);
  scrollY = 300;
  nav.dispatch("click", { target: navRefLink }); // second ref click must NOT overwrite 0 with 300
  returnBtn.click();
  assert.deepStrictEqual(scrollCalls[scrollCalls.length - 1], [0, 0]);
  assert.strictEqual(returnBtn.hidden, true);

  scrollY = 800;
  nav.dispatch("click", { target: navRefLink });
  assert.strictEqual(returnBtn.hidden, false);
  tocMenu.setAttribute("open", "");
  tocMenu.dispatch("click", { target: chLink });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(returnBtn.hidden, true);

  // 6. Outside click & Escape close <details> and Escape focuses <summary>
  tocMenu.setAttribute("open", "");
  emitDoc("click", { target: outside });
  assert.strictEqual(tocMenu.open, false);

  summary.focused = false;
  emitDoc("keydown", { key: "Escape" });
  assert.strictEqual(summary.focused, false);

  tocMenu.setAttribute("open", "");
  emitDoc("keydown", { key: "Enter" });
  assert.strictEqual(tocMenu.open, true);
  emitDoc("keydown", { key: "Escape" });
  assert.strictEqual(tocMenu.open, false);
  assert.strictEqual(summary.focused, true);

  // A change of layout moves the original unit up by 500px. Keep its viewport offset.
  const block = chapter.appendChild(new FakeEl("div", { cls: "lg-unit" }));
  let blockY = 1800;
  block.getBoundingClientRect = () => ({ top: blockY - scrollY, bottom: blockY + 100 - scrollY, height: 100 });
  scrollY = 1720;
  refIpaLink.click();
  assert.ok(ipa.focused);
  window.location.hash = "#sec-1";
  emitDoc("hashchange");
  blockY -= 500;
  scrollY = 125;
  emitDoc("click", { target: introLink });
  window.location.hash = "#sec-0--intro";
  emitDoc("popstate");
  returnBtn.click();
  assert.strictEqual(scrollY, 1220);
  assert.strictEqual(window.location.hash, "#sec-2");
  assert.ok(block.focused && returnBtn.hidden);

  const inlineRef = chapter.appendChild(new FakeEl("a", { attrs: { href: "#sec-1" } }));
  emitDoc("click", { target: inlineRef, ctrlKey: true });
  assert.ok(returnBtn.hidden);
  emitDoc("click", { target: inlineRef });
  assert.ok(!returnBtn.hidden);
  window.location.hash = "#top";
  emitDoc("hashchange");
  assert.ok(returnBtn.hidden);
  refIpaLink.click();
  window.location.hash = "#sec-2--note";
  emitDoc("popstate");
  assert.ok(returnBtn.hidden);

  // The last paragraph starts just below the header, but the next chapter fills most of the screen.
  chapter.getBoundingClientRect = () => ({ top: -1200, bottom: 190 });
  next.getBoundingClientRect = () => ({ top: 230, bottom: 1400 });
  next.appendChild(new FakeEl("h2")).getBoundingClientRect = () => ({ top: 250, bottom: 300 });
  scrollY = blockY - 90;
  location.hash = "#sec-2";
  block.focused = false;
  refIpaLink.click();
  location.hash = "#sec-1";
  scrollY = 50;
  blockY -= 200;
  returnBtn.click();
  assert.strictEqual(location.hash, "#sec-2");
  assert.ok(block.focused);
  assert.strictEqual(block.getBoundingClientRect().top, 90);

  // 7. Safe when global.window is undefined
  delete global.window;
  nav.dispatch("click", { target: navRefLink });
  assert.strictEqual(returnBtn.hidden, false);
  returnBtn.click();
  assert.strictEqual(returnBtn.hidden, true);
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

    # Without .lg-tr elements, TOC/return <script> is STILL emitted, while STORAGE_KEY is omitted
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
assert.strictEqual(page.globalBtn.textContent, "Скрыть переводы");
assert.strictEqual(page.root.dataset.hideTr, undefined);
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 0);
assert.strictEqual(store.size, 0);

page.globalBtn.click();
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
assert.strictEqual(page.root.dataset.hideTr, "1");
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 2);
assert.strictEqual(store.get(expectedKey), "1");

page = mount(viewerCode); // simulated reload with hide preference saved -> creates buttons once on init
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "true");
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
assert.strictEqual(page.root.dataset.hideTr, "1");
assert.strictEqual(page.main.querySelectorAll(".lg-tr-toggle").length, 2);

page.globalBtn.click(); // disable hide
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.globalBtn.textContent, "Скрыть переводы");
assert.strictEqual(page.root.dataset.hideTr, undefined);
assert.strictEqual(store.has(expectedKey), false);

page = mount(viewerCode); // simulated reload after clearing -> 0 lazy buttons created
assert.strictEqual(page.globalBtn.getAttribute("aria-pressed"), "false");
assert.strictEqual(page.globalBtn.textContent, "Скрыть переводы");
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
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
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
assert.strictEqual(page.globalBtn.textContent, "Показать переводы");
assert.strictEqual(page.root.dataset.hideTr, "1");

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


def test_export_epub_to_html_inlines_css_fonts_inline_styles_and_blocks_css_xss(
    tmp_path: Path,
) -> None:
    """MR H2: Inline EPUB CSS (BOM, </style escape, @import strip, strict url() allowlist) and inline style attrs."""
    files = _sample_epub_files()
    font_bytes = b"wOF2-fake-font-data"
    otf_bytes = b"OTTO-fake-otf"
    svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>'
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata>\n"
        '    <dc:identifier id="uid">urn:uuid:css-sec</dc:identifier>\n'
        "    <dc:title>CSS Security Book</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="styles/book.css" media-type="text/css"/>\n'
        '    <item id="img-owl" href="images/owl.png" media-type="image/png"/>\n'
        '    <item id="img-jpg" href="images/cover.jpg" media-type="image/jpg"/>\n'
        '    <item id="img-svg" href="images/icon.svg" media-type="image/svg+xml"/>\n'
        '    <item id="font-woff2" href="fonts/book.woff2" media-type="application/font-woff2"/>\n'
        '    <item id="font-otf" href="fonts/book.otf" media-type="application/vnd.ms-opentype"/>\n'
        '    <item id="aud" href="audio/clip.mp3" media-type="audio/mpeg"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine><itemref idref=\"ch1\"/></spine>\n"
        "</package>\n"
    ).encode("utf-8")
    files["OEBPS/fonts/book.woff2"] = font_bytes
    files["OEBPS/fonts/book.otf"] = otf_bytes
    files["OEBPS/images/icon.svg"] = svg_bytes
    files["OEBPS/audio/clip.mp3"] = b"ID3-fake-mp3"
    # UTF-8 BOM + @import variants + </style breakout + safe/unsafe url()
    files["OEBPS/styles/book.css"] = (
        "\ufeff"
        '@import url("https://evil.example/a;b.css") screen;\n'
        '@import "relative.css";\n'
        "@\\69 mport 'escaped.css';\n"
        '@font-face { font-family: Book; src: url("../fonts/book.woff2") format("woff2"), url("../fonts/book.otf") format("opentype"); }\n'
        '.bg-ok { background: url("../images/owl.png"); }\n'
        '.bg-jpg { background: url("../images/cover.jpg"); }\n'
        '.bg-svg { background: url("../images/icon.svg#badge"); }\n'
        '.clip-ok { clip-path: url(#clip-1); }\n'
        '.data-ok { background: url("data:image/png;base64,iVBORw0KGgo="); }\n'
        '.ext-ok { background: url("https://cdn.example/f.png"); }\n'
        '.xss-1 { background: url("java\\73 cript:alert(1)"); }\n'
        '.xss-2 { background: \\75 rl("javascript:alert(2)"); }\n'
        ".xss-3 { background: url(data:text/html,<script>alert(3)</script>); }\n"
        '.no-audio { background: url("../audio/clip.mp3"); }\n'
        '.breakout::after { content: "</STYLE><script>alert(4)</script></style>"; }\n'
    ).encode("utf-8")
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        '<head><title>Ch1</title><link rel="stylesheet" href="../styles/book.css"/></head>\n'
        '<body><h1>Ch 1</h1>'
        '<div style="background-image: url(\'../images/owl.png\'); clip-path: url(#c1)">Inline OK</div>'
        '<div STYLE="background: url(\'java\\73 cript:alert(5)\'); color: navy">Inline XSS 1</div>'
        '<div style="background: url(data:text/html,evil)">Inline XSS 2</div>'
        "</body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "css_sec.epub"
    _write_epub(epub_path, files)
    out_dir = tmp_path / "css_sec_out"
    result = export_epub_to_html(epub_path, out_dir)
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    assert [p.name for p in out_dir.iterdir()] == ["index.html"]
    assert result["stylesheets"] == ["OEBPS/styles/book.css"]
    # Unique embedded assets: book.css + book.woff2 + book.otf + owl.png + cover.jpg + icon.svg = 6 (NOT clip.mp3!)
    assert result["assets_count"] == 6

    # BOM removed, @import stripped, </style escaped (head has only 2 closing </style> tags: epub css + wrapper css)
    assert "\ufeff" not in content
    assert "@import" not in content.lower()
    assert "evil.example" not in content
    assert "relative.css" not in content
    assert "escaped.css" not in content
    assert content.lower().count("</style>") == 2
    assert r"<\/style>" in content

    # Safe URLs inlined/preserved; image/jpg normalized to image/jpeg; audio NOT inlined; XSS neutralized
    png_b64 = base64.b64encode(PNG_1X1).decode("ascii")
    jpg_b64 = base64.b64encode(JPEG_1X1).decode("ascii")
    woff_b64 = base64.b64encode(font_bytes).decode("ascii")
    otf_b64 = base64.b64encode(otf_bytes).decode("ascii")
    svg_b64 = base64.b64encode(svg_bytes).decode("ascii")
    assert f"url(data:application/font-woff2;base64,{woff_b64})" in content
    assert f"url(data:application/vnd.ms-opentype;base64,{otf_b64})" in content
    assert f"url(data:image/png;base64,{png_b64})" in content
    assert f"url(data:image/jpeg;base64,{jpg_b64})" in content
    assert f"url(data:image/svg+xml;base64,{svg_b64}#badge)" in content
    assert "clip-path: url(#clip-1);" in content
    assert 'url("data:image/png;base64,iVBORw0KGgo=")' in content
    assert 'url("https://cdn.example/f.png")' in content
    assert "ID3-fake-mp3" not in content
    assert "audio/mpeg" not in content
    assert "javascript:" not in content.lower()
    assert "java\\73" not in content.lower()
    assert "data:text/html" not in content.lower()
    assert ".xss-1 { background: none; }" in content
    assert ".xss-2 { background: none; }" in content
    assert ".xss-3 { background: none; }" in content
    assert ".no-audio { background: none; }" in content
    # Inline style attributes sanitized & inlined identically
    assert f"background-image: url(data:image/png;base64,{png_b64}); clip-path: url(#c1)" in content
    assert 'style="background: none; color: navy"' in content
    assert 'style="background: none"' in content

    # ZipSlip in CSS url() and inline style="..." must still raise ValueError
    css_zipslip = dict(files)
    css_zipslip["OEBPS/styles/book.css"] = b'.evil { background: url("../../../etc/passwd"); }\n'
    epub_css_slip = tmp_path / "css_slip.epub"
    _write_epub(epub_css_slip, css_zipslip)
    with pytest.raises(ValueError, match="path traversal"):
        export_epub_to_html(epub_css_slip, tmp_path / "css_slip_out")

    inline_zipslip = dict(files)
    inline_zipslip["OEBPS/styles/book.css"] = b".ok { color: black; }\n"
    inline_zipslip["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<div style="background: url(\'../../../etc/passwd\')">bad</div>'
        "</body></html>\n"
    ).encode("utf-8")
    epub_inline_slip = tmp_path / "inline_slip.epub"
    _write_epub(epub_inline_slip, inline_zipslip)
    with pytest.raises(ValueError, match="path traversal"):
        export_epub_to_html(epub_inline_slip, tmp_path / "inline_slip_out")


def test_export_epub_to_html_cleans_non_inlinable_media_srcset_non_spine_links_and_object_svg(
    tmp_path: Path,
) -> None:
    """MR H2: Strip non-spine <a href>, relative srcset, audio/video/background assets, and SVG on <object data>."""
    files = _sample_epub_files()
    svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>'
    files["OEBPS/images/diagram.svg"] = svg_bytes
    files["OEBPS/audio/track.mp3"] = b"MP3DATA"
    files["OEBPS/video/clip.mp4"] = b"MP4DATA"
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata><dc:title>Media Cleanup</dc:title><dc:language>en</dc:language></metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        '    <item id="img-owl" href="images/owl.png" media-type="image/png"/>\n'
        '    <item id="img-cover" href="images/cover.jpg" media-type="image/jpeg"/>\n'
        '    <item id="img-svg" href="images/diagram.svg" media-type="image/svg+xml"/>\n'
        '    <item id="aud" href="audio/track.mp3" media-type="audio/mpeg"/>\n'
        '    <item id="vid" href="video/clip.mp4" media-type="video/mp4"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine><itemref idref=\"ch1\"/></spine>\n"
        "</package>\n"
    ).encode("utf-8")
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        "<head><title>Ch 1</title></head>\n"
        '<body background="../images/owl.png">'
        "<h1>Media</h1>"
        '<p><a href="../images/owl.png">Download owl</a></p>'
        '<img src="../images/owl.png" srcset="../images/cover.jpg 2x, ../images/owl.png 1x" alt="Owl"/>'
        '<img src="../images/owl.png" srcset="../images/cover.jpg 1x, https://cdn.example/owl.png 2x" alt="Mixed"/>'
        '<img src="../images/diagram.svg" alt="SVG img ok"/>'
        '<picture><source src="../images/cover.jpg"/><img src="../images/owl.png" alt="Pic"/></picture>'
        '<audio src="../audio/track.mp3"><source src="../audio/track.mp3"/></audio>'
        '<video src="../video/clip.mp4" poster="../images/owl.png"><source src="../video/clip.mp4"/></video>'
        '<object data="data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSkvPg==">svg obj data</object>'
        '<object data="../images/diagram.svg">svg obj rel</object>'
        '<object data="../images/owl.png">png obj rel</object>'
        '<table background="data:image/svg+xml,&lt;svg/&gt;"><tr><td>cell</td></tr></table>'
        "</body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "media_cleanup.epub"
    _write_epub(epub_path, files)
    result = export_epub_to_html(epub_path, tmp_path / "media_out")
    content = Path(result["index_path"]).read_text(encoding="utf-8")
    main_html = re.search(r"<main>(.*)</main>", content, re.DOTALL).group(1)  # type: ignore[union-attr]

    # Non-spine <a href="../images/owl.png"> stripped
    assert "<a>Download owl</a>" in main_html
    # Relative srcset removed completely on Owl; Mixed keeps only external https entry
    owl_img = re.search(r'<img[^>]*alt="Owl"[^>]*>', main_html)
    assert owl_img is not None and "srcset=" not in owl_img.group(0)
    assert "data:image/png;base64," in owl_img.group(0)
    mixed_img = re.search(r'<img[^>]*alt="Mixed"[^>]*>', main_html)
    assert mixed_img is not None and 'srcset="https://cdn.example/owl.png 2x"' in mixed_img.group(0)
    # SVG allowed in <img>, <source src> image inlined, <video poster> inlined
    svg_b64 = base64.b64encode(svg_bytes).decode("ascii")
    assert f'src="data:image/svg+xml;base64,{svg_b64}"' in main_html
    assert '<source src="data:image/jpeg;base64,' in main_html
    assert '<video poster="data:image/png;base64,' in main_html
    # Audio/video/object/background stripped; NO base64 audio/video; NO data:image/svg+xml on <object>
    assert "<audio><source></audio>" in main_html
    assert "<source></video>" in main_html
    assert "<object>svg obj data</object>" in main_html
    assert "<object>svg obj rel</object>" in main_html
    assert "<object>png obj rel</object>" in main_html
    assert "background=" not in main_html
    assert "audio/mpeg" not in content and "video/mp4" not in content
    assert "MP3DATA" not in content and "MP4DATA" not in content


def test_export_epub_to_html_groups_poem_units_and_normalizes_headings_and_ref_targets(
    tmp_path: Path,
) -> None:
    """MR H2: `.lg-poem-group` grouping, chapter kicker `<h4>-<h6>` -> `p.lg-chapter-kicker`, `aside.linguary-previously h3`, `ru->en` lang, ref targets."""
    files = _sample_epub_files()
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0" unique-identifier="uid">\n'
        "  <metadata>\n"
        "    <dc:title>Стихи и главы</dc:title>\n"
        "    <dc:language>ru</dc:language>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="css" href="linguary.css" media-type="text/css"/>\n'
        '    <item id="legend" href="linguary/legend.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ipa" href="ipa-custom.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="epigraph" href="Text/epigraph.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="legend"/>\n'
        '    <itemref idref="ipa"/>\n'
        '    <itemref idref="epigraph"/>\n'
        '    <itemref idref="ch1"/>\n'
        "  </spine>\n"
        "</package>\n"
    ).encode("utf-8")
    files["OEBPS/ipa-custom.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="ru">\n'
        "<head><title>Ключ к транскрипции</title></head>\n"
        '<body><section id="ipa-key" class="lg-sec lg-newpage"><h1>Ключ к транскрипции</h1></section></body></html>\n'
    ).encode("utf-8")
    # Epigraph has <h4> WITHOUT <h2> -> <h4> must NOT become .lg-chapter-kicker
    files["OEBPS/Text/epigraph.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="ru">\n'
        "<head><title>Эпиграф</title></head>\n"
        '<body><h4 id="ep-h4">Посвящение</h4><p class="lg-src">Для читателя.</p></body></html>\n'
    ).encode("utf-8")
    # Chapter 1 has h4/h5 kickers (with lg-src) before h1->h2, prose, post-h2 h4, aside.linguary-previously h2,
    # speech-guide h2, blockquote poem runs, single poem, and non-poem break
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="ru">\n'
        "<head><title>Глава 1</title></head>\n"
        '<body><section>'
        '<div class="lg-unit"><h4 id="k1" class="lg-src" lang="ru">— ГЛАВА ПЕРВАЯ —</h4>'
        '<p class="lg-tr lg-heading-tr" lang="en">— CHAPTER ONE —</p></div>'
        '<div class="lg-unit"><h5 id="k2" class="lg-src">ЧАСТЬ I</h5></div>'
        '<div class="lg-unit"><h1 class="lg-src">Сортировочная шляпа</h1></div>'
        '<section class="lg-front">'
        '<aside class="linguary-previously"><h2>Ранее в книге</h2><h4>Note</h4><p>Summary</p></aside>'
        '<section class="lg-speech-guide"><h2>Особенности речи</h2></section>'
        "</section>"
        '<div class="lg-unit"><p class="lg-src">Проза перед стихом.</p></div>'
        '<h4 id="sub-after">Подзаголовок после прозы</h4>'
        "<blockquote>"
        '<div class="lg-unit lg-end lg-poem lg-quote" id="l1" data-block-id="b1">'
        '<p class="lg-src">Строка 1</p><p class="lg-tr">Line 1</p></div>'
        '<div class="lg-unit lg-end lg-poem lg-quote" id="l2" data-block-ids="b2,b3">'
        '<p class="lg-src">Строка 2</p><p class="lg-tr">Line 2</p></div>'
        '<p class="break">Пауза</p>'
        '<div class="lg-unit lg-end lg-poem lg-quote" id="l3">'
        '<p class="lg-src">Одиночная строка</p><p class="lg-tr">Solo line</p></div>'
        "</blockquote>"
        '<div class="lg-unit lg-poem" id="s1"><p class="lg-src">Куплет 1</p><p class="lg-tr">V1</p></div>'
        '<div class="lg-unit lg-poem" id="s2"><p class="lg-src">Куплет 2</p><p class="lg-tr">V2</p></div>TAIL_KEEP'
        '<div class="lg-unit lg-poem" id="s3"><p class="lg-src">После хвоста</p><p class="lg-tr">After tail</p></div>'
        "</section></body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "poems_headings.epub"
    _write_epub(epub_path, files)
    result = export_epub_to_html(epub_path, tmp_path / "poems_out")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    # ru->en book keeps <html lang="ru"> and <h1 lang="ru">
    assert '<html lang="ru">' in content
    assert '<h1 lang="ru">Стихи и главы</h1>' in content
    assert '<span class="lg-html-topbar-title" lang="ru">Стихи и главы</span>' in content

    # Reference targets: both linguary/legend.xhtml and section.lg-sec outside linguary/ carry data-lg-ref-target="1"
    assert '<a href="#sec-0" lang="ru" data-lg-ref-target="1">Как устроена эта книга</a>' in content
    assert '<a href="#sec-1" lang="ru" data-lg-ref-target="1">Ключ к транскрипции</a>' in content
    assert '<a href="#sec-2" lang="ru">Эпиграф</a>' in content
    assert '<a href="#sec-3" lang="ru">Сортировочная шляпа</a>' in content

    # Kickers before chapter <h2> converted to p.lg-chapter-kicker preserving id/lang/classes; epigraph & post-h2 h4 untouched
    assert '<p id="sec-3--k1" class="lg-chapter-kicker lg-src" lang="ru">— ГЛАВА ПЕРВАЯ —</p>' in content
    assert '<p id="sec-3--k2" class="lg-chapter-kicker lg-src">ЧАСТЬ I</p>' in content
    assert '<h4 id="sec-2--ep-h4">Посвящение</h4>' in content
    assert '<h4 id="sec-3--sub-after">Подзаголовок после прозы</h4>' in content
    assert '<aside class="linguary-previously"><h3>Ранее в книге</h3><h4>Note</h4>' in content
    assert '<section class="lg-speech-guide"><h2>Особенности речи</h2></section>' in content

    # Poem grouping: 2 groups (>= 2 contiguous poem units), broken by <p class="break"> and non-whitespace TAIL_KEEP
    from lxml import html as lxml_html

    tree = lxml_html.fromstring(content)
    groups = tree.xpath('//div[@class="lg-poem-group"]')
    assert len(groups) == 2
    assert [el.get("id") for el in groups[0]] == ["sec-3--l1", "sec-3--l2"]
    assert groups[0][0].get("data-block-id") == "b1"
    assert groups[0][1].get("data-block-ids") == "b2,b3"
    assert groups[0].getparent().tag == "blockquote"
    assert [el.get("id") for el in groups[1]] == ["sec-3--s1", "sec-3--s2"]
    assert groups[1].tail == "TAIL_KEEP"
    # Single poem units l3 and s3 are NOT wrapped in .lg-poem-group
    assert tree.xpath('//div[@id="sec-3--l3"]/ancestor::div[@class="lg-poem-group"]') == []
    assert tree.xpath('//div[@id="sec-3--s3"]/ancestor::div[@class="lg-poem-group"]') == []


def test_export_epub_to_html_blocks_css_crlf_bad_string_and_quoted_paren_bypasses(
    tmp_path: Path,
) -> None:
    """MR H2 security regression: CSS CRLF escapes/continuations, <bad-string-token>, hex-escape+LF, unquoted url(/*), and url(\"x)\" foo) bypasses."""
    files = _sample_epub_files()
    files["OEBPS/linguary.css"] = (
        # 1. CRLF line continuation inside string before url(javascript:...) and @import
        '.a { content: "a\\\r\n"; background: url("javascript:alert(1)"); }\r\n'
        '.b { content: "a\\\r\n"; } @import "https://evil.example/x.css";\r\n'
        # 2. CRLF/FF after hex escape in @import and url(
        '@\\69\r\nmport "https://evil.example/y.css";\r\n'
        '.c { background: \\75\r\nrl("javascript:alert(2)"); }\r\n'
        '.c2 { background: \\75\frl("javascript:alert(2b)"); }\r\n'
        # 3. Unclosed <bad-string-token> with /* before newline must NOT swallow following comment/url
        '.d { content: "unclosed /*\n'
        'background: url("javascript:alert(3)"); }\n'
        ".d2 { content: 'unclosed2 /*\r\n"
        "background: url('javascript:alert(3b)'); }\r\n"
        # 4. Quoted paren inside malformed url("x)" foo) / url('x)' foo) must NOT leave dangling quote
        '.e { background: url("x)" foo); background-image: url("javascript:alert(4)"); }\n'
        ".f { background: url('x)' foo); background-image: url('javascript:alert(5)'); }\n"
        '.g { background: url("unclosed\n); background-image: url("javascript:alert(6)"); }\n'
        '.h { background: url(foo "x)" bar); background-image: url("javascript:alert(7)"); }\n'
        # 5. Hex escape absorbing \n inside string (CSS §4.3.7) before url() and @import
        '.i { content: "x\\73\ny"; background: url("javascript:alert(8)"); }\n'
        '.i2 { content: "x\\73\ny"; } @import "https://evil.example/hex-nl.css";\n'
        '.i3 { background: url("java\\73\ncript:alert(9)"); }\n'
        # 6. `/*` inside unquoted url(foo/*) is NOT a comment (CSS §4.3.6) — standalone & inside @import
        '.j { background: url(foo/*); content: "*/);"; } .j2 { background: url("javascript:alert(10)"); }\n'
        '.j3 { background: url(foo/*); content: "*/);"; } @import "https://evil.example/unquoted-comment.css";\n'
        '@import /*c*/ url(foo/*) screen and (min-width: 1px); content: "*/);"; .k { background: url("javascript:alert(11)"); }\n'
        '.l { background: url("x)" /*c*/ (a) "y)" \\)); background-image: url("javascript:alert(11b)"); }\n'
        '.m { background: url(/*x*/ "a" /*); } .m2 { background: url("javascript:alert(11c)"); } /* */); }\n'
        # 7. Comments around quoted URL still inline cleanly
        '.ok-comment { background: url(/*c*/ "images/owl.png" /*c*/); }\n'
        '.ok { background: url("images/owl.png"); }\n'
    ).encode("utf-8")
    files["OEBPS/Text/ch1.xhtml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        '<head><title>Ch 1</title><link rel="stylesheet" href="../linguary.css"/></head>\n'
        "<body><h1>Ch 1</h1>"
        '<div style="background: url(\'x)\' foo); background-image: url(\'javascript:alert(12)\')">Inline 1</div>'
        '<div style="content: &quot;a\\&#13;&#10;&quot;; background: url(&quot;javascript:alert(13)&quot;)">Inline 2</div>'
        '<div style="content: &quot;x\\73&#10;y&quot;; background: url(&quot;javascript:alert(14)&quot;)">Inline 3</div>'
        '<div style="background: url(foo/*); content: &quot;*/);&quot;; background-image: url(&quot;javascript:alert(15)&quot;)">Inline 4</div>'
        '<div style="background: url(/*c*/ &quot;../images/owl.png&quot; /*c*/)">Inline 5</div>'
        "</body></html>\n"
    ).encode("utf-8")

    epub_path = tmp_path / "css_bypasses.epub"
    _write_epub(epub_path, files)
    result = export_epub_to_html(epub_path, tmp_path / "css_bypasses_out")
    content = Path(result["index_path"]).read_text(encoding="utf-8")

    assert "javascript:" not in content.lower()
    assert "alert(" not in content
    assert "evil.example" not in content
    assert "@import" not in content.lower()
    assert ".e { background: none; background-image: none; }" in content
    assert ".f { background: none; background-image: none; }" in content
    assert ".g { background: none; background-image: none; }" in content
    assert ".h { background: none; background-image: none; }" in content
    assert '.i { content: "x\\73\ny"; background: none; }' in content
    assert ".i3 { background: none; }" in content
    assert '.j { background: none; content: "*/);"; } .j2 { background: none; }' in content
    assert '.k { background: none; }' in content
    assert 'style="background: none; background-image: none"' in content
    png_b64 = base64.b64encode(PNG_1X1).decode("ascii")
    assert f".ok-comment {{ background: url(data:image/png;base64,{png_b64}); }}" in content
    assert f".ok {{ background: url(data:image/png;base64,{png_b64}); }}" in content
    assert f'style="background: url(data:image/png;base64,{png_b64})"' in content




@pytest.mark.parametrize("in_linguary_folder", [True, False])
def test_export_epub_to_html_legend_only_translation_has_no_global_toggle(
    tmp_path: Path, in_linguary_folder: bool
) -> None:
    from lxml import html

    files = _sample_epub_files()
    legend = files.pop("OEBPS/linguary/legend.xhtml").replace(
        b"<body>",
        b'<body><section class="lg-sec"><p>Translation example</p></section>'
        b'<div class="lg-unit"><p class="lg-tr">Visible legend translation</p></div>',
    )
    legend_path = "linguary/legend.xhtml" if in_linguary_folder else "Text/legend.xhtml"
    files[f"OEBPS/{legend_path}"] = legend
    files["OEBPS/content.opf"] = files["OEBPS/content.opf"].replace(
        b"linguary/legend.xhtml", legend_path.encode()
    )
    files["OEBPS/Text/ch1.xhtml"] = files["OEBPS/Text/ch1.xhtml"].replace(
        b"lg-tr", b"source-only"
    )
    epub = tmp_path / "legend_only.epub"
    _write_epub(epub, files)

    result = export_epub_to_html(epub, tmp_path / "legend_only_html")
    tree = html.parse(result["index_path"])
    example = tree.xpath('//p[@class="lg-tr"]')
    assert len(example) == 1
    assert example[0].text == "Visible legend translation"
    assert example[0].xpath('ancestor::section[@id="sec-0" and contains(@class, "lg-html-ref-section")]')
    assert not tree.xpath('//*[@class="lg-html-tr-toggle"]')
    assert tree.xpath('//section[@id="sec-0"][@data-lg-legend]')


def test_export_epub_to_html_preserves_mixed_stanzas_legacy_and_legend_without_js(
    tmp_path: Path,
) -> None:
    from lxml import html

    files = _sample_epub_files()
    files["OEBPS/linguary/legend.xhtml"] = files["OEBPS/linguary/legend.xhtml"].replace(
        b"</body>", b'<p class="lg-tr" id="legend-example">Visible legend translation</p></body>'
    )
    units = []
    for name in ("legacy1", "legacy2", "stanza1", "stanza2", "break", "single"):
        if name == "break":
            units.append("<p>Prose break.</p>")
            continue
        stanza_class = "" if name.startswith("legacy") else " lg-poem-stanza"
        units.append(
            f'<div class="lg-unit lg-poem{stanza_class}" id="{name}">'
            f'<p class="lg-src">Water rises<a href="#{name}-note">1</a><br/>By the shore.</p>'
            f'<p class="lg-tr">{name} translation</p>'
            f'<ol class="lg-notes"><li id="{name}-note">A note.</li></ol></div>'
        )
    files["OEBPS/Text/ch1.xhtml"] = files["OEBPS/Text/ch1.xhtml"].replace(
        b"</section>", f"<blockquote>{''.join(units)}</blockquote></section>".encode()
    )
    epub = tmp_path / "mixed_stanzas.epub"
    _write_epub(epub, files)

    result = export_epub_to_html(epub, tmp_path / "mixed_stanzas_html")
    tree = html.parse(result["index_path"])
    chapter_quote = tree.xpath('//section[@id="sec-1"]//blockquote')[0]
    assert [child.get("class") for child in chapter_quote] == [
        "lg-poem-group", "lg-stanza-group", None, "lg-unit lg-poem lg-poem-stanza"
    ]
    assert [el.text for el in chapter_quote.xpath('.//p[@class="lg-tr"]')] == [
        f"{name} translation" for name in ("legacy1", "legacy2", "stanza1", "stanza2", "single")
    ]
    for link in chapter_quote.xpath('.//a'):
        assert len(tree.xpath('//*[@id=$target]', target=link.get("href").removeprefix("#"))) == 1
    assert tree.xpath('//*[@id="sec-0--legend-example"]/ancestor::section[contains(@class, "lg-html-ref-section")]')
    assert not tree.xpath('//button[not(ancestor::template)]')
    assert tree.xpath('//template/button[@class="lg-html-tr-toggle"]')
    style = "".join(tree.xpath("//style/text()"))
    assert 'html[data-hide-tr="1"] .lg-html-ref-section .lg-tr { display: block; }' in style
    print_css = style.split("@media print")[-1]
    assert '.lg-html-nav' in print_css and '.lg-tr-toggle { display: none !important;' in print_css
    assert 'content-visibility: visible' in print_css and '.lg-tr { display: block;' in print_css


@pytest.mark.parametrize("translation", ["", "  The Owl  ", "La <em>chouette</em>"])
def test_html_toc_uses_only_main_heading_translation(tmp_path: Path, translation: str) -> None:
    from lxml import html

    files = _sample_epub_files()
    files["OEBPS/Text/ch1.xhtml"] = (
        '<html lang="en"><body>'
        '<div class="lg-unit"><h4>One</h4><p class="lg-heading-tr">Un</p></div>'
        '<section xml:lang="fr"><div class="lg-unit"><h1 lang="en">The Owl</h1>'
        f'<p class="lg-heading-tr">{translation}</p></div></section>'
        '<div class="lg-unit"><h2>More</h2><p class="lg-heading-tr">Suite</p></div>'
        '</body></html>'
    ).encode()
    epub = tmp_path / "chapter.epub"
    _write_epub(epub, files)
    tree = html.parse(export_epub_to_html(epub, tmp_path)["index_path"])
    links = tree.xpath('//nav//a[@href="#sec-1"] | //header//a[@href="#sec-1"]')
    assert len(links) == 2
    for link in links:
        assert link.text.strip() == "The Owl"
        assert [(el.get("lang"), el.text) for el in link] == (
            [("fr", "La chouette")] if translation.startswith("La") else []
        )
