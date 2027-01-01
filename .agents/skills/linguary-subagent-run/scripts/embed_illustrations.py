"""Thin Python shim delegating EPUB illustration embedding to `linguary.adapters.epub`.

Imports `linguary.adapters.epub.illustrations` and `linguary.adapters.epub.images` directly
(zero subprocess overhead, preserving exact `ValueError` exceptions and direct Python calls)
while retaining a lightweight read-only SQLite loader for standalone `--db` CLI invocations
and a fast zero-subprocess `detect_image_format` helper even outside the Linguary venv.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SRC_DIR = _REPO_ROOT / "src"


def _cleanup_failed_linguary_imports(pre_modules: set[str]) -> None:
    for mod_name in list(sys.modules):
        if mod_name not in pre_modules and (
            mod_name == "linguary" or mod_name.startswith("linguary.")
        ):
            sys.modules.pop(mod_name, None)


def _import_core_symbols() -> dict[str, Any] | None:
    if sys.version_info < (3, 15):
        return None

    def _load() -> dict[str, Any]:
        from linguary.adapters.epub.illustrations import (
            DEFAULT_ILLUSTRATION_STYLE,
            DEFAULT_JPEG_QUALITY,
            DEFAULT_MAX_IMAGE_DIMENSION,
            ILLUSTRATION_CSS,
            MAX_ILLUSTRATION_BYTES,
            MONOCHROME_ILLUSTRATION_STYLES,
            STYLE_IMAGE_OPTIMIZATION_PROFILES,
            VALID_ILLUSTRATION_STYLES,
            _parse_xml,
            _resolve_href_to_zip_path,
            detect_image_format,
            embed_illustrations_into_epub as core_embed,
            optimize_image_for_epub,
            read_image_dimensions,
            resolve_image_optimization_profile,
            validate_illustration_style,
        )
        from linguary.application.ports.epub import (
            IllustrationBlockMapping,
            IllustrationSectionMapping,
        )

        return {
            "DEFAULT_ILLUSTRATION_STYLE": DEFAULT_ILLUSTRATION_STYLE,
            "DEFAULT_JPEG_QUALITY": DEFAULT_JPEG_QUALITY,
            "DEFAULT_MAX_IMAGE_DIMENSION": DEFAULT_MAX_IMAGE_DIMENSION,
            "ILLUSTRATION_CSS": ILLUSTRATION_CSS,
            "MAX_ILLUSTRATION_BYTES": MAX_ILLUSTRATION_BYTES,
            "MONOCHROME_ILLUSTRATION_STYLES": MONOCHROME_ILLUSTRATION_STYLES,
            "STYLE_IMAGE_OPTIMIZATION_PROFILES": STYLE_IMAGE_OPTIMIZATION_PROFILES,
            "VALID_ILLUSTRATION_STYLES": VALID_ILLUSTRATION_STYLES,
            "_parse_xml": _parse_xml,
            "_resolve_href_to_zip_path": _resolve_href_to_zip_path,
            "detect_image_format": detect_image_format,
            "_core_embed_illustrations_into_epub": core_embed,
            "optimize_image_for_epub": optimize_image_for_epub,
            "read_image_dimensions": read_image_dimensions,
            "resolve_image_optimization_profile": resolve_image_optimization_profile,
            "validate_illustration_style": validate_illustration_style,
            "IllustrationBlockMapping": IllustrationBlockMapping,
            "IllustrationSectionMapping": IllustrationSectionMapping,
        }

    pre_modules = set(sys.modules)
    try:
        return _load()
    except (ImportError, SyntaxError, NameError):
        _cleanup_failed_linguary_imports(pre_modules)

    src_str = str(_SRC_DIR)
    added_to_path = False
    try:
        if _SRC_DIR.is_dir() and src_str not in sys.path:
            sys.path.insert(0, src_str)
            added_to_path = True
        return _load()
    except (ImportError, SyntaxError, NameError):
        if added_to_path:
            with contextlib.suppress(ValueError):
                sys.path.remove(src_str)
        _cleanup_failed_linguary_imports(pre_modules)
        return None


_CORE = _import_core_symbols()
if _CORE is not None:
    DEFAULT_ILLUSTRATION_STYLE: str = _CORE["DEFAULT_ILLUSTRATION_STYLE"]
    DEFAULT_JPEG_QUALITY: int = _CORE["DEFAULT_JPEG_QUALITY"]
    DEFAULT_MAX_IMAGE_DIMENSION: int = _CORE["DEFAULT_MAX_IMAGE_DIMENSION"]
    ILLUSTRATION_CSS: str = _CORE["ILLUSTRATION_CSS"]
    MAX_ILLUSTRATION_BYTES: int = _CORE["MAX_ILLUSTRATION_BYTES"]
    MONOCHROME_ILLUSTRATION_STYLES: frozenset[str] = _CORE["MONOCHROME_ILLUSTRATION_STYLES"]
    STYLE_IMAGE_OPTIMIZATION_PROFILES: dict[str, tuple[int, int]] = _CORE[
        "STYLE_IMAGE_OPTIMIZATION_PROFILES"
    ]
    VALID_ILLUSTRATION_STYLES: frozenset[str] = _CORE["VALID_ILLUSTRATION_STYLES"]
    _parse_xml: Any = _CORE["_parse_xml"]
    _resolve_href_to_zip_path: Any = _CORE["_resolve_href_to_zip_path"]
    detect_image_format: Callable[[bytes], tuple[str, str]] = _CORE["detect_image_format"]
    _core_embed_illustrations_into_epub: Any = _CORE["_core_embed_illustrations_into_epub"]
    optimize_image_for_epub: Any = _CORE["optimize_image_for_epub"]
    read_image_dimensions: Any = _CORE["read_image_dimensions"]
    resolve_image_optimization_profile: Any = _CORE["resolve_image_optimization_profile"]
    validate_illustration_style: Callable[[object], str] = _CORE["validate_illustration_style"]
    IllustrationBlockMapping: Any = _CORE["IllustrationBlockMapping"]
    IllustrationSectionMapping: Any = _CORE["IllustrationSectionMapping"]
else:
    DEFAULT_ILLUSTRATION_STYLE = "monochrome_ink"
    DEFAULT_JPEG_QUALITY = 78
    DEFAULT_MAX_IMAGE_DIMENSION = 1000
    ILLUSTRATION_CSS = ""
    MAX_ILLUSTRATION_BYTES = 25 * 1024 * 1024
    MONOCHROME_ILLUSTRATION_STYLES = frozenset({"monochrome_ink"})
    STYLE_IMAGE_OPTIMIZATION_PROFILES = {
        "monochrome_ink": (1000, 78),
        "ink_watercolor": (850, 72),
    }
    VALID_ILLUSTRATION_STYLES = frozenset({"monochrome_ink", "ink_watercolor"})
    _core_embed_illustrations_into_epub = None
    IllustrationBlockMapping = None
    IllustrationSectionMapping = None
    _parse_xml = None
    _resolve_href_to_zip_path = None
    optimize_image_for_epub = None
    read_image_dimensions = None
    resolve_image_optimization_profile = None

    def validate_illustration_style(style: object) -> str:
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

    def detect_image_format(data: bytes) -> tuple[str, str]:
        """Fast zero-subprocess PNG/JPEG/WebP magic-bytes validator."""
        if not data:
            raise ValueError("Empty image data; invalid image signature")
        if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
            return (".png", "image/png")
        if data.startswith(b"\xff\xd8\xff") and len(data) >= 12:
            return (".jpg", "image/jpeg")
        if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return (".webp", "image/webp")
        raise ValueError(
            "Unsupported or invalid image magic bytes (expected PNG, JPEG, or WebP)"
        )


def _load_sections_from_sqlite(db_path: Path) -> dict[str, Any]:
    """Read `(sections, document_blocks)` read-only from SQLite for legacy standalone usage."""
    source_db = Path(db_path)
    if not source_db.is_file():
        raise FileNotFoundError(f"Database not found: {source_db}")
    conn = sqlite3.connect(f"{source_db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        section_rows = conn.execute(
            "SELECT id, source_resource_path FROM sections"
        ).fetchall()
        sections: dict[str, Any] = {}
        for sec_id, src_path in section_rows:
            sid = str(sec_id)
            block_rows = conn.execute(
                'SELECT id, type, "order", text FROM document_blocks '
                'WHERE section_id = ? ORDER BY "order" ASC',
                (sid,),
            ).fetchall()
            blocks = tuple(
                IllustrationBlockMapping(
                    id=str(row[0]),
                    type=str(row[1]),
                    order=int(row[2]),
                    text=str(row[3]),
                )
                for row in block_rows
            )
            sections[sid] = IllustrationSectionMapping(
                section_id=sid,
                source_resource_path=str(src_path or ""),
                blocks=blocks,
            )
        return sections
    finally:
        conn.close()


def embed_illustrations_into_epub(
    *,
    epub_path: Path | str,
    db_path: Path | str | None = None,
    sections: Mapping[str, Any] | None = None,
    manifest_path: Path | str,
    output_path: Path | str | None = None,
    allowed_root: Path | str | None = None,
    max_image_bytes: int = MAX_ILLUSTRATION_BYTES,
    style: str | None = None,
    max_image_dimension: int | None = None,
    jpeg_quality: int | None = None,
    optimize_images: bool = True,
    warn_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Embed illustrations from `manifest_path` into `epub_path` via Linguary's EPUB adapter."""
    if _core_embed_illustrations_into_epub is None:
        raise RuntimeError(
            "linguary.adapters.epub.illustrations is not importable in this Python environment; "
            "run under `uv run python` or invoke `linguary illustrations embed`."
        )
    if sections is None:
        if db_path is None:
            raise ValueError("Either `sections` or `db_path` must be provided")
        resolved_sections: Mapping[str, Any] = _load_sections_from_sqlite(Path(db_path))
    else:
        resolved_sections = sections
    return _core_embed_illustrations_into_epub(
        epub_path=epub_path,
        sections=resolved_sections,
        manifest_path=manifest_path,
        output_path=output_path,
        allowed_root=allowed_root,
        max_image_bytes=max_image_bytes,
        style=style,
        max_image_dimension=max_image_dimension,
        jpeg_quality=jpeg_quality,
        optimize_images=optimize_images,
        warn_fn=warn_fn,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Embed generated illustrations into an exported Linguary EPUB 3."
    )
    parser.add_argument("--epub", required=True, type=Path, help="Input EPUB 3 file path.")
    parser.add_argument(
        "--db",
        required=True,
        type=Path,
        help="Linguary SQLite database path (linguary.db, opened read-only).",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to illustrations_manifest.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output EPUB path (defaults to atomic in-place update of --epub).",
    )
    parser.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Optional root directory restricting allowed image_path files (defaults to manifest parent).",
    )
    parser.add_argument(
        "--style",
        default=None,
        choices=sorted(VALID_ILLUSTRATION_STYLES),
        help="Optional illustration style override (defaults to manifest 'style' or 'monochrome_ink').",
    )
    parser.add_argument(
        "--max-dimension",
        type=int,
        default=None,
        help=(
            "Maximum width/height in pixels before downscaling "
            "(default: style profile — 1000 for monochrome_ink, 850 for ink_watercolor)."
        ),
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=None,
        help=(
            "JPEG quality 1..100 "
            "(default: style profile — 78 for monochrome_ink, 72 for ink_watercolor)."
        ),
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Embed original image bytes without resizing or JPEG re-encoding.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = embed_illustrations_into_epub(
        epub_path=args.epub,
        db_path=args.db,
        manifest_path=args.manifest,
        output_path=args.output,
        allowed_root=args.allowed_root,
        style=args.style,
        max_image_dimension=args.max_dimension,
        jpeg_quality=args.jpeg_quality,
        optimize_images=not args.no_optimize,
        warn_fn=lambda msg: print(msg, file=sys.stderr),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "DEFAULT_ILLUSTRATION_STYLE",
    "DEFAULT_JPEG_QUALITY",
    "DEFAULT_MAX_IMAGE_DIMENSION",
    "ILLUSTRATION_CSS",
    "MAX_ILLUSTRATION_BYTES",
    "MONOCHROME_ILLUSTRATION_STYLES",
    "STYLE_IMAGE_OPTIMIZATION_PROFILES",
    "VALID_ILLUSTRATION_STYLES",
    "detect_image_format",
    "embed_illustrations_into_epub",
    "main",
    "optimize_image_for_epub",
    "read_image_dimensions",
    "resolve_image_optimization_profile",
    "validate_illustration_style",
]


if __name__ == "__main__":
    raise SystemExit(main())
