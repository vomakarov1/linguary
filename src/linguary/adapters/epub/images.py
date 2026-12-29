"""Image inspection, EPUB optimization, atomic file writes, and EPUB ZIP entry helpers.

Centralizes Pillow-based raster image handling and EPUB packaging primitives used across
the EPUB export and illustration adapters:

- magic-byte validation for PNG/JPEG/WebP;
- safe dimension probing via ``PIL.Image`` (catching ``DecompressionBombError`` explicitly
  alongside ``OSError``/``ValueError`` so SVG, corrupt, and oversized images never break
  export) with a pure-stdlib header parser fallback;
- style-aware progressive JPEG optimization with EXIF orientation normalization and alpha
  compositing onto white;
- thread-safe atomic writes with explicit ``0o644`` permissions;
- deterministic ZIP entry writing with ``0o644 << 16`` external attributes, ``ZIP_STORED``
  for ``mimetype`` (with empty extra field) and already-compressed media, and
  ``ZIP_DEFLATED`` for XML/XHTML/CSS text payloads.
"""

from __future__ import annotations

import io
import os
import posixpath
import struct
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_ILLUSTRATION_STYLE: str = "monochrome_ink"
VALID_ILLUSTRATION_STYLES: frozenset[str] = frozenset({"monochrome_ink", "ink_watercolor"})
MONOCHROME_ILLUSTRATION_STYLES: frozenset[str] = frozenset({"monochrome_ink"})
STYLE_IMAGE_OPTIMIZATION_PROFILES: dict[str, tuple[int, int]] = {
    "monochrome_ink": (1000, 78),
    "ink_watercolor": (850, 72),
}

ZIP_ENTRY_EXTERNAL_ATTR: int = 0o644 << 16
STORED_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".gif",
        ".avif",
        ".mp3",
        ".mp4",
        ".m4a",
        ".m4v",
        ".aac",
        ".ogg",
        ".opus",
        ".webm",
        ".woff",
        ".woff2",
    }
)

_EXIF_ORIENTATION_TAG: int = 274
_EXIF_TRANSPOSE_ORIENTATIONS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 7, 8})
_EXIF_SWAP_AXIS_ORIENTATIONS: frozenset[int] = frozenset({5, 6, 7, 8})
_JPEG_SOF_MARKERS: frozenset[int] = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def validate_illustration_style(style: object) -> str:
    """Validate and normalize illustration style (``monochrome_ink`` or ``ink_watercolor``)."""
    if not isinstance(style, str):
        raise ValueError(
            f"Unsupported illustration style={style!r}; "
            f"expected one of {sorted(VALID_ILLUSTRATION_STYLES)}"
        )
    norm = style.strip().lower()
    if norm not in VALID_ILLUSTRATION_STYLES:
        raise ValueError(
            f"Unsupported illustration style={style!r}; "
            f"expected one of {sorted(VALID_ILLUSTRATION_STYLES)}"
        )
    return norm


def resolve_image_optimization_profile(
    style: str,
    *,
    max_dimension: int | None = None,
    quality: int | None = None,
) -> tuple[int, int]:
    """Resolve ``(max_dimension, quality)`` for ``style``, applying defaults when ``None``."""
    norm_style = validate_illustration_style(style)
    default_dim, default_quality = STYLE_IMAGE_OPTIMIZATION_PROFILES[norm_style]
    eff_dim = default_dim if max_dimension is None else max_dimension
    eff_quality = default_quality if quality is None else quality
    if isinstance(eff_dim, bool) or not isinstance(eff_dim, int) or eff_dim < 1:
        raise ValueError(f"max_dimension must be a positive integer, got {eff_dim!r}")
    if (
        isinstance(eff_quality, bool)
        or not isinstance(eff_quality, int)
        or not (1 <= eff_quality <= 100)
    ):
        raise ValueError(f"quality must be an integer in 1..100, got {eff_quality!r}")
    return eff_dim, eff_quality


def detect_image_format(data: bytes) -> tuple[str, str]:
    """Validate PNG/JPEG/WebP magic bytes and return ``(extension, media_type)``."""
    if not data:
        raise ValueError("Empty image data; invalid image signature")
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return (".png", "image/png")
    if data.startswith(b"\xff\xd8\xff") and len(data) >= 12:
        return (".jpg", "image/jpeg")
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return (".webp", "image/webp")
    raise ValueError("Unsupported or invalid image magic bytes (expected PNG, JPEG, or WebP)")


def _within_pixel_limit(width: int, height: int) -> bool:
    if width <= 0 or height <= 0:
        return False
    limit = Image.MAX_IMAGE_PIXELS
    if limit is not None and width * height > limit * 2:
        return False
    return True


def _read_dimensions_from_headers(data: bytes) -> tuple[int, int] | None:
    """Parse ``(width, height)`` from raw PNG, JPEG, or WebP headers without full decoding."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        return (width, height) if _within_pixel_limit(width, height) else None

    if data.startswith(b"\xff\xd8\xff"):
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
            if marker in _JPEG_SOF_MARKERS:
                if seg_len >= 7:
                    height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
                    return (width, height) if _within_pixel_limit(width, height) else None
                break
            idx += seg_len
        return None

    if len(data) >= 25 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
            return (width, height) if _within_pixel_limit(width, height) else None
        if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
            width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return (width, height) if _within_pixel_limit(width, height) else None
        if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return (width, height) if _within_pixel_limit(width, height) else None
    return None


def _exif_orientation(img: Image.Image) -> int | None:
    try:
        raw = img.getexif().get(_EXIF_ORIENTATION_TAG)
    except (OSError, ValueError, KeyError, AttributeError):
        return None
    return raw if isinstance(raw, int) else None


def read_image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Return display ``(width, height)`` via Pillow with header fallback, or ``None``.

    Explicitly catches ``Image.DecompressionBombError`` (which inherits from ``Exception``,
    not ``OSError``/``ValueError``) so oversized, broken, or SVG payloads never crash export.
    """
    if not data:
        return None
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if _exif_orientation(img) in _EXIF_SWAP_AXIS_ORIENTATIONS:
                width, height = height, width
            if width > 0 and height > 0:
                return (int(width), int(height))
            return None
    except Image.DecompressionBombError:
        return None
    except (OSError, ValueError):
        return _read_dimensions_from_headers(data)


def optimize_image_for_epub(
    data: bytes,
    *,
    style: str = DEFAULT_ILLUSTRATION_STYLE,
    max_dimension: int | None = None,
    quality: int | None = None,
    warn_fn: Callable[[str], None] | None = None,
    label: str | None = None,
) -> tuple[bytes, str, str, str]:
    """Resize and re-encode an illustration to progressive JPEG via Pillow.

    Returns ``(output_bytes, extension, media_type, backend)`` where ``backend`` is
    ``"pil"``, ``"original_smaller"``, or ``"fallback"``.
    """
    norm_style = validate_illustration_style(style)
    eff_max_dimension, eff_quality = resolve_image_optimization_profile(
        norm_style,
        max_dimension=max_dimension,
        quality=quality,
    )
    orig_ext, orig_mime = detect_image_format(data)
    grayscale = norm_style in MONOCHROME_ILLUSTRATION_STYLES
    target_mode = "L" if grayscale else "RGB"

    try:
        with Image.open(io.BytesIO(data)) as img:
            was_transposed = _exif_orientation(img) in _EXIF_TRANSPOSE_ORIENTATIONS
            transposed = ImageOps.exif_transpose(img)
            work = img.copy() if transposed is None or transposed is img else transposed

            needs_resize = max(work.size) > eff_max_dimension
            has_alpha = work.mode in {"RGBA", "LA", "PA", "RGBa"} or (
                work.mode == "P" and "transparency" in work.info
            )
            if has_alpha:
                rgba = work.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                work = Image.alpha_composite(background, rgba)

            if needs_resize:
                work.thumbnail((eff_max_dimension, eff_max_dimension), Image.Resampling.LANCZOS)

            if work.mode != target_mode:
                work = work.convert(target_mode)

            buf = io.BytesIO()
            work.save(
                buf,
                format="JPEG",
                quality=eff_quality,
                optimize=True,
                progressive=True,
            )
            opt_bytes = buf.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        target = f" for {label}" if label else ""
        msg = (
            f"image optimization failed{target} (Pillow error: {exc}); "
            "keeping original image bytes unchanged."
        )
        if warn_fn is not None:
            warn_fn(msg)
        return (data, orig_ext, orig_mime, "fallback")

    try:
        out_ext, out_mime = detect_image_format(opt_bytes)
    except ValueError as exc:
        target = f" for {label}" if label else ""
        msg = (
            f"image optimization produced invalid output{target} ({exc}); "
            "keeping original image bytes unchanged."
        )
        if warn_fn is not None:
            warn_fn(msg)
        return (data, orig_ext, orig_mime, "fallback")

    if not needs_resize and not was_transposed and len(opt_bytes) >= len(data):
        return (data, orig_ext, orig_mime, "original_smaller")

    return (opt_bytes, out_ext, out_mime, "pil")


def is_stored_media_path(name: str) -> bool:
    """Return whether ``name`` points to pre-compressed media best stored with ``ZIP_STORED``."""
    return posixpath.splitext(name)[1].lower() in STORED_MEDIA_EXTENSIONS


def write_bytes_atomic(path: Path | str, data: bytes, *, mode: int = 0o644) -> Path:
    """Thread-safely write ``data`` to ``path`` via a sibling temp file with ``mode`` permissions."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_zip_entry(
    archive: zipfile.ZipFile,
    name: str,
    data: bytes | str,
    *,
    compress_type: int | None = None,
    external_attr: int = ZIP_ENTRY_EXTERNAL_ATTR,
) -> None:
    """Write an EPUB ZIP entry with ``0o644`` external mode and media-aware compression."""
    payload = data.encode("utf-8") if isinstance(data, str) else data
    info = zipfile.ZipInfo(name)
    if name == "mimetype":
        resolved_compress = zipfile.ZIP_STORED
        info.extra = b""
    elif compress_type is not None:
        resolved_compress = compress_type
    elif is_stored_media_path(name):
        resolved_compress = zipfile.ZIP_STORED
    else:
        resolved_compress = zipfile.ZIP_DEFLATED
    info.compress_type = resolved_compress
    info.external_attr = external_attr
    archive.writestr(info, payload, compress_type=resolved_compress)


__all__ = [
    "DEFAULT_ILLUSTRATION_STYLE",
    "MONOCHROME_ILLUSTRATION_STYLES",
    "STORED_MEDIA_EXTENSIONS",
    "STYLE_IMAGE_OPTIMIZATION_PROFILES",
    "VALID_ILLUSTRATION_STYLES",
    "ZIP_ENTRY_EXTERNAL_ATTR",
    "detect_image_format",
    "is_stored_media_path",
    "optimize_image_for_epub",
    "read_image_dimensions",
    "resolve_image_optimization_profile",
    "validate_illustration_style",
    "write_bytes_atomic",
    "write_zip_entry",
]
