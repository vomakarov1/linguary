"""Unit tests for `linguary.adapters.epub.images` (MR E2)."""

from __future__ import annotations

import io
import os
import random
import stat
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from linguary.adapters.epub.images import (
    ZIP_ENTRY_EXTERNAL_ATTR,
    detect_image_format,
    is_stored_media_path,
    optimize_image_for_epub,
    read_image_dimensions,
    resolve_image_optimization_profile,
    validate_illustration_style,
    write_bytes_atomic,
    write_zip_entry,
)


def _make_png(width: int, height: int, *, mode: str = "RGB", noisy: bool = False) -> bytes:
    img = Image.new(mode, (width, height))
    if noisy:
        rng = random.Random(42)
        channels = len(img.getbands())
        pixels = bytearray(width * height * channels)
        for i in range(0, len(pixels), channels):
            base = rng.randint(20, 235)
            pixels[i] = base
            if channels >= 3:
                pixels[i + 1] = (base + 30) & 0xFF
                pixels[i + 2] = (base + 70) & 0xFF
            if channels == 4:
                # Top-left quarter transparent, rest opaque to verify alpha compositing onto white
                px_idx = i // channels
                x, y = px_idx % width, px_idx // width
                pixels[i + 3] = 0 if (x < width // 4 and y < height // 4) else 255
        img = Image.frombytes(mode, (width, height), bytes(pixels))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(
    width: int,
    height: int,
    *,
    mode: str = "RGB",
    exif_orientation: int | None = None,
) -> bytes:
    img = Image.new(mode, (width, height), (30, 60, 200) if mode == "RGB" else (0, 200, 100, 0))
    if mode == "RGB" and width >= 4 and height >= 4:
        # Paint top-left corner bright red so EXIF rotation is visually verifiable
        for y in range(height // 2):
            for x in range(width // 2):
                img.putpixel((x, y), (240, 20, 20))
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {"format": "JPEG", "quality": 90}
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        save_kwargs["exif"] = exif
    img.save(buf, **save_kwargs)
    return buf.getvalue()


def _make_webp(width: int, height: int, *, lossless: bool = False) -> bytes:
    img = Image.new("RGB", (width, height), (80, 140, 200))
    buf = io.BytesIO()
    img.save(buf, format="WEBP", lossless=lossless)
    return buf.getvalue()


def _make_decompression_bomb_png(width: int = 20_000, height: int = 20_000) -> bytes:
    """Create a tiny valid-CRC PNG header whose pixel count exceeds Pillow's bomb threshold."""

    def _chunk(chunk_type: bytes, payload: bytes) -> bytes:
        body = chunk_type + payload
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")


def _jpeg_sof_marker_and_channels(data: bytes) -> tuple[int, int] | None:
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
            _prec, _h, _w, nf = struct.unpack(">BHHB", data[idx + 2 : idx + 8])
            return marker, nf
        idx += seg_len
    return None


def test_detect_image_format_accepts_png_jpeg_webp_and_rejects_invalid() -> None:
    assert detect_image_format(_make_png(4, 4)) == (".png", "image/png")
    assert detect_image_format(_make_jpeg(4, 4)) == (".jpg", "image/jpeg")
    assert detect_image_format(_make_webp(4, 4)) == (".webp", "image/webp")

    for bad in (
        b"",
        b"\x89PNG\r\n",
        b"\xff\xd8\xffshort",
        b"RIFF\x00\x00\x00\x00WAVEfmt ",
        b'<svg xmlns="http://www.w3.org/2000/svg"/>',
        b"not an image",
    ):
        with pytest.raises(ValueError):
            detect_image_format(bad)


def test_read_image_dimensions_png_jpeg_webp_exif_and_header_fallback() -> None:
    assert read_image_dimensions(_make_png(123, 77)) == (123, 77)
    assert read_image_dimensions(_make_jpeg(210, 140)) == (210, 140)
    assert read_image_dimensions(_make_webp(96, 64, lossless=False)) == (96, 64)
    assert read_image_dimensions(_make_webp(88, 52, lossless=True)) == (88, 52)

    # EXIF orientation 6 (90 deg CW): raw 400x200 displays as 200x400
    rotated_jpeg = _make_jpeg(400, 200, exif_orientation=6)
    assert read_image_dimensions(rotated_jpeg) == (200, 400)

    # Truncated headers where Pillow raises UnidentifiedImageError -> fallback header parser works
    png_stub = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", 1400, 1200, 8, 6, 0, 0, 0)
        + b"\x00" * 16
    )
    assert read_image_dimensions(png_stub) == (1400, 1200)

    # Oversized PNG header stub (no valid CRC so Pillow raises OSError) still blocked by pixel limit
    huge_png_stub = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", 20_000, 20_000, 8, 2, 0, 0, 0)
        + b"\x00" * 16
    )
    assert read_image_dimensions(huge_png_stub) is None

    # Truncated JPEG with APP0 + SOF0 -> Pillow raises UnidentifiedImageError, fallback parses SOF0
    app0_seg = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0_seg = b"\xff\xc0" + struct.pack(">H", 11) + b"\x08" + struct.pack(">HH", 480, 640) + b"\x01\x01\x11\x00"
    jpeg_stub = b"\xff\xd8" + app0_seg + b"\xff\x01" + sof0_seg + b"\xff\xda"
    assert read_image_dimensions(jpeg_stub) == (640, 480)
    assert read_image_dimensions(b"\xff\xd8\xff\xda") is None

    # Truncated WebP headers (VP8L, VP8X, VP8 ) -> fallback parses exact dimensions
    vp8l_bits = ((32 - 1) & 0x3FFF) | (((24 - 1) & 0x3FFF) << 14)
    webp_vp8l_stub = b"RIFF\x11\x00\x00\x00WEBPVP8L\x05\x00\x00\x00\x2f" + struct.pack("<I", vp8l_bits)
    assert len(webp_vp8l_stub) == 25
    assert read_image_dimensions(webp_vp8l_stub) == (32, 24)

    vp8x_w = (320 - 1).to_bytes(3, "little")
    vp8x_h = (240 - 1).to_bytes(3, "little")
    webp_vp8x_stub = b"RIFF\x16\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00" + vp8x_w + vp8x_h
    assert read_image_dimensions(webp_vp8x_stub) == (320, 240)

    webp_vp8_stub = (
        b"RIFF\x16\x00\x00\x00WEBPVP8 \x0a\x00\x00\x00\x00\x00\x00\x9d\x01\x2a"
        + struct.pack("<HH", 180, 90)
    )
    assert read_image_dimensions(webp_vp8_stub) == (180, 90)


def test_read_image_dimensions_svg_corrupt_and_decompression_bomb_return_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svg_bytes = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
        b'<rect width="400" height="300"/></svg>'
    )
    assert read_image_dimensions(svg_bytes) is None
    assert read_image_dimensions(b"") is None
    assert read_image_dimensions(b"totally corrupt payload") is None

    # Real Pillow DecompressionBombError (20000x20000 = 400M pixels > 2 * MAX_IMAGE_PIXELS)
    bomb_png = _make_decompression_bomb_png()
    with pytest.raises(Image.DecompressionBombError):
        Image.open(io.BytesIO(bomb_png))
    assert read_image_dimensions(bomb_png) is None

    # Explicit catch even if Pillow raises DecompressionBombError on an otherwise valid PNG
    tiny_png = _make_png(10, 10)

    def _raise_bomb(_fp: object) -> None:
        raise Image.DecompressionBombError("synthetic bomb")

    monkeypatch.setattr(Image, "open", _raise_bomb)
    assert read_image_dimensions(tiny_png) is None


def test_optimize_image_for_epub_monochrome_watercolor_resize_rgb_and_progressive() -> None:
    noisy_rgba = _make_png(1200, 900, mode="RGBA", noisy=True)

    mono_bytes, mono_ext, mono_mime, mono_backend = optimize_image_for_epub(
        noisy_rgba, style="monochrome_ink"
    )
    assert (mono_ext, mono_mime, mono_backend) == (".jpg", "image/jpeg", "pil")
    assert len(mono_bytes) < len(noisy_rgba)
    assert _jpeg_sof_marker_and_channels(mono_bytes) == (0xC2, 1)
    with Image.open(io.BytesIO(mono_bytes)) as mono_img:
        assert mono_img.size == (1000, 750)
        assert mono_img.mode == "L"
        assert mono_img.info.get("progressive") == 1
        # Transparent top-left region composited onto white background
        top_left_luma = mono_img.getpixel((10, 10))
        assert isinstance(top_left_luma, int) and top_left_luma >= 245

    wc_bytes, wc_ext, wc_mime, wc_backend = optimize_image_for_epub(
        noisy_rgba, style="ink_watercolor"
    )
    assert (wc_ext, wc_mime, wc_backend) == (".jpg", "image/jpeg", "pil")
    assert len(wc_bytes) < len(noisy_rgba)
    assert _jpeg_sof_marker_and_channels(wc_bytes) == (0xC2, 3)
    with Image.open(io.BytesIO(wc_bytes)) as wc_img:
        assert wc_img.size == (850, 638)
        assert wc_img.mode == "RGB"
        assert wc_img.info.get("progressive") == 1
        top_left_rgb = wc_img.getpixel((10, 10))
        assert isinstance(top_left_rgb, tuple) and all(c >= 245 for c in top_left_rgb)

    # Palette PNG with transparency and CMYK JPEG convert cleanly to RGB progressive JPEG
    p_img = Image.new("P", (1100, 600), 0)
    p_img.putpalette([255, 0, 0, 0, 128, 255] + [0] * 762)
    p_buf = io.BytesIO()
    p_img.save(p_buf, format="PNG", transparency=0)
    p_out, p_ext, p_mime, p_backend = optimize_image_for_epub(
        p_buf.getvalue(), style="ink_watercolor"
    )
    assert (p_ext, p_mime, p_backend) == (".jpg", "image/jpeg", "pil")
    with Image.open(io.BytesIO(p_out)) as checked_p:
        assert checked_p.mode == "RGB"
        assert max(checked_p.size) == 850
        assert checked_p.info.get("progressive") == 1

    cmyk_jpeg = _make_jpeg(900, 600, mode="CMYK")
    cmyk_out, cmyk_ext, cmyk_mime, cmyk_backend = optimize_image_for_epub(
        cmyk_jpeg, style="ink_watercolor"
    )
    assert (cmyk_ext, cmyk_mime, cmyk_backend) == (".jpg", "image/jpeg", "pil")
    with Image.open(io.BytesIO(cmyk_out)) as checked_cmyk:
        assert checked_cmyk.mode == "RGB"
        assert max(checked_cmyk.size) == 850
        assert checked_cmyk.info.get("progressive") == 1


def test_optimize_image_for_epub_applies_exif_transpose() -> None:
    # 400x200 landscape buffer with EXIF orientation 6 (90 deg CW -> upright 200x400)
    rotated_jpeg = _make_jpeg(400, 200, exif_orientation=6)
    out_bytes, ext, mime, backend = optimize_image_for_epub(
        rotated_jpeg, style="ink_watercolor"
    )
    assert (ext, mime, backend) == (".jpg", "image/jpeg", "pil")
    with Image.open(io.BytesIO(out_bytes)) as img:
        assert img.size == (200, 400)
        assert img.getexif().get(274) is None
        assert img.info.get("progressive") == 1
        # Original top-left red quadrant rotates 90 deg CW to top-right quadrant
        top_right = img.getpixel((150, 50))
        bottom_left = img.getpixel((50, 350))
        assert isinstance(top_right, tuple) and top_right[0] > 180 and top_right[2] < 80
        assert isinstance(bottom_left, tuple) and bottom_left[2] > 140 and bottom_left[0] < 80


def test_optimize_image_for_epub_original_smaller_fallback_and_validation() -> None:
    tiny_png = _make_png(1, 1)
    out_tiny, ext_tiny, mime_tiny, backend_tiny = optimize_image_for_epub(
        tiny_png, style="monochrome_ink"
    )
    assert (out_tiny, ext_tiny, mime_tiny, backend_tiny) == (
        tiny_png,
        ".png",
        "image/png",
        "original_smaller",
    )

    warnings: list[str] = []
    corrupt_png = b"\x89PNG\r\n\x1a\n" + b"corrupt-payload-bytes" * 4
    out_bad, ext_bad, mime_bad, backend_bad = optimize_image_for_epub(
        corrupt_png, style="monochrome_ink", warn_fn=warnings.append, label="m1.png"
    )
    assert (out_bad, ext_bad, mime_bad, backend_bad) == (
        corrupt_png,
        ".png",
        "image/png",
        "fallback",
    )
    assert len(warnings) == 1 and "m1.png" in warnings[0]

    bomb_warnings: list[str] = []
    bomb_png = _make_decompression_bomb_png()
    out_bomb, ext_bomb, mime_bomb, backend_bomb = optimize_image_for_epub(
        bomb_png, style="ink_watercolor", warn_fn=bomb_warnings.append, label="bomb.png"
    )
    assert (out_bomb, ext_bomb, mime_bomb, backend_bomb) == (
        bomb_png,
        ".png",
        "image/png",
        "fallback",
    )
    assert len(bomb_warnings) == 1 and "bomb.png" in bomb_warnings[0]

    assert validate_illustration_style("  Monochrome_Ink ") == "monochrome_ink"
    assert resolve_image_optimization_profile("monochrome_ink") == (1000, 78)
    assert resolve_image_optimization_profile("ink_watercolor") == (850, 72)

    with pytest.raises(ValueError, match="Unsupported illustration style"):
        optimize_image_for_epub(tiny_png, style="bad_style")
    with pytest.raises(ValueError, match="Unsupported illustration style"):
        validate_illustration_style(123)
    with pytest.raises(ValueError, match="max_dimension"):
        resolve_image_optimization_profile("monochrome_ink", max_dimension=0)
    with pytest.raises(ValueError, match="quality"):
        resolve_image_optimization_profile("monochrome_ink", quality=101)
    with pytest.raises(ValueError, match="quality"):
        resolve_image_optimization_profile("monochrome_ink", quality=True)


def test_write_bytes_atomic_sets_0644_cleans_up_on_error_and_is_thread_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "book.epub"
    prev_umask = os.umask(0o077)
    try:
        written = write_bytes_atomic(target, b"initial-content")
    finally:
        os.umask(prev_umask)
    assert written == target
    assert target.read_bytes() == b"initial-content"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644

    # Failure during replace must preserve previous file and remove temporary artifact
    def _boom(_src: object, _dst: object) -> None:
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="synthetic replace failure"):
        write_bytes_atomic(target, b"partial-content")
    assert target.read_bytes() == b"initial-content"
    assert list(target.parent.glob("*.tmp")) == []
    monkeypatch.undo()

    # Concurrent atomic writes to the same path must never collide or leave temp files
    payloads = {f"payload-{i:02d}".encode() * 64 for i in range(16)}

    def _worker(blob: bytes) -> None:
        write_bytes_atomic(target, blob)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, payloads))

    assert target.read_bytes() in payloads
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert list(target.parent.glob("*.tmp")) == []


def test_write_zip_entry_sets_0644_mode_and_media_compression(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.epub"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        write_zip_entry(archive, "mimetype", "application/epub+zip")
        write_zip_entry(archive, "META-INF/container.xml", b"<container/>")
        write_zip_entry(archive, "OEBPS/ch1.xhtml", b"<html/>")
        write_zip_entry(archive, "OEBPS/linguary.css", b"body { color: inherit; }")
        write_zip_entry(archive, "OEBPS/images/vector.svg", b"<svg/>")
        write_zip_entry(archive, "OEBPS/images/cover.jpg", b"\xff\xd8\xff\xd9")
        write_zip_entry(archive, "OEBPS/images/UPPER.PNG", b"\x89PNG\r\n\x1a\n")
        write_zip_entry(archive, "OEBPS/images/scene.webp", b"RIFF0000WEBP")
        write_zip_entry(archive, "OEBPS/fonts/body.woff2", b"wOF2")
        write_zip_entry(archive, "OEBPS/audio/clip.mp3", b"ID3")
        write_zip_entry(
            archive,
            "OEBPS/raw.txt",
            b"explicit-store",
            compress_type=zipfile.ZIP_STORED,
        )

    assert is_stored_media_path("OEBPS/images/cover.JPG") is True
    assert is_stored_media_path("OEBPS/images/vector.svg") is False
    assert is_stored_media_path("OEBPS/ch1.xhtml") is False

    with zipfile.ZipFile(archive_path, "r") as archive:
        infos = archive.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert infos[0].external_attr == ZIP_ENTRY_EXTERNAL_ATTR == (0o644 << 16)
        assert archive.read("mimetype") == b"application/epub+zip"

        by_name = {info.filename: info for info in infos}
        for media_name in (
            "OEBPS/images/cover.jpg",
            "OEBPS/images/UPPER.PNG",
            "OEBPS/images/scene.webp",
            "OEBPS/fonts/body.woff2",
            "OEBPS/audio/clip.mp3",
        ):
            assert by_name[media_name].compress_type == zipfile.ZIP_STORED
            assert by_name[media_name].external_attr == (0o644 << 16)

        for text_name in (
            "META-INF/container.xml",
            "OEBPS/ch1.xhtml",
            "OEBPS/linguary.css",
            "OEBPS/images/vector.svg",
        ):
            assert by_name[text_name].compress_type == zipfile.ZIP_DEFLATED
            assert by_name[text_name].external_attr == (0o644 << 16)

        assert by_name["OEBPS/raw.txt"].compress_type == zipfile.ZIP_STORED
        assert by_name["OEBPS/raw.txt"].external_attr == (0o644 << 16)
