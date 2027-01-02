"""EPUB 3 illustration embedding adapter built over `linguary.adapters.epub.images`.

Reads an `illustrations_manifest.json` alongside a clean `sections` mapping (produced from
`CanonicalDocument` without any direct database dependency), maps each moment's
`insert_after_block_id` to the target `<div class="lg-unit ...">` in its chapter XHTML
(`block_id` -> `exact` -> `ordinal` -> `section_end`), injects valid EPUB 3 `<figure>`
markup with intrinsic `width`/`height` attributes, optimizes raster images via Pillow,
adds image assets under `{opf_dir}/images/` without clobbering existing entries, registers
unique XML NCName `<item id="lg-ill-...">` entries in the OPF `<manifest>`, appends
`.lg-illustration` CSS idempotently, and atomically writes the EPUB with `0o644` file
permissions and media-aware ZIP entries (`ZIP_STORED` + `0o644 << 16`).
"""

from __future__ import annotations

import io
import json
import posixpath
import re
import stat
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from linguary.adapters.epub.images import (
    DEFAULT_ILLUSTRATION_STYLE,
    MONOCHROME_ILLUSTRATION_STYLES,
    STYLE_IMAGE_OPTIMIZATION_PROFILES,
    VALID_ILLUSTRATION_STYLES,
    detect_image_format,
    optimize_image_for_epub,
    read_image_dimensions,
    resolve_image_optimization_profile,
    validate_illustration_style,
    write_bytes_atomic,
    write_zip_entry,
)
from linguary.application.ports.epub import (
    EmbeddedIllustration,
    EmbedIllustrationsRequest,
    EmbedIllustrationsResult,
    EpubIllustrationEmbedError,
    FailedIllustrationEmbed,
    IllustrationBlockMapping,
    IllustrationSectionMapping,
)

XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
DCTERMS_NS = "http://purl.org/dc/terms/"
XML_NS = "http://www.w3.org/XML/1998/namespace"

ILLUSTRATION_CSS = """\
.lg-illustration {
  margin: 1.2em auto;
  text-align: center;
  page-break-inside: avoid;
  break-inside: avoid;
}
.lg-illustration img {
  display: block;
  max-width: 100%;
  height: auto;
  margin: 0 auto;
}
.lg-illustration-caption {
  margin-top: 0.45em;
  font-size: 0.85em;
  font-style: italic;
  color: inherit;
  opacity: 0.8;
  text-align: center;
}
"""

_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_ILLUSTRATION_CONTAINER_TAGS = frozenset({"blockquote", "ol", "ul"})
_TRAILING_NOTE_CLASSES = frozenset({"lg-notes", "lg-endnotes", "footnotes", "endnotes"})
_TRAILING_NOTE_EPUB_TYPES = frozenset({"endnotes", "footnotes", "rearnotes"})
_DOCTYPE_TEXT_RE = re.compile(r"<!DOCTYPE\b[^>]*>", re.IGNORECASE)
_XML_DECL_RE = re.compile(rb"^(<\?xml\b[^>]*\?>\s*)", re.IGNORECASE)
_XML_ENCODING_RE = re.compile(
    r"(<\?xml\b[^>]*\bencoding\s*=\s*['\"])([^'\"]+)(['\"])",
    re.IGNORECASE,
)
_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NCNAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_FILENAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CSS_ILLUSTRATION_RE = re.compile(r"\.lg-illustration\b")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

MAX_ILLUSTRATION_BYTES: int = 25 * 1024 * 1024  # 25 MiB
DEFAULT_MAX_IMAGE_DIMENSION: int = 1000
DEFAULT_JPEG_QUALITY: int = 78


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _clean_xml_text(text: str) -> str:
    return _ILLEGAL_XML_CHARS_RE.sub("", text)


def _normalize_text(text: str) -> str:
    """Normalize quotes, dashes, ellipses, and whitespace for robust block-to-unit matching."""
    normalized = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201b", "'")
        .replace("\u2032", "'")
        .replace("`", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u201e", '"')
        .replace("\u00ab", '"')
        .replace("\u00bb", '"')
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2015", "-")
        .replace("\u2212", "-")
        .replace("\u2026", "...")
    )
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()


def _assert_safe_zip_path(
    path: str,
    *,
    allow_dotdot_resolution: bool = False,
    context: str = "ZIP path",
) -> str:
    """Validate and normalize an internal EPUB ZIP path, rejecting traversal/ZipSlip."""
    if not isinstance(path, str):
        raise ValueError(f"Unsafe {context}: expected string")
    raw = path.strip()
    if not raw:
        raise ValueError(f"Unsafe {context}: empty path")
    if "\x00" in raw or "\\" in raw:
        raise ValueError(f"Unsafe {context} (backslash or NUL byte): {path!r}")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise ValueError(f"Unsafe {context} (absolute path): {path!r}")
    if not allow_dotdot_resolution and ".." in raw.split("/"):
        raise ValueError(f"Unsafe {context} (path traversal): {path!r}")
    normalized = posixpath.normpath(raw)
    if normalized.startswith("./"):
        normalized = normalized[2:]
    if (
        not normalized
        or normalized in {".", ".."}
        or normalized.startswith("/")
        or normalized.startswith("../")
        or "/../" in f"/{normalized}/"
    ):
        raise ValueError(f"Unsafe {context} (path traversal): {path!r}")
    return normalized


def _decode_xml_bytes(data: bytes) -> str:
    """Decode XML/XHTML bytes (including UTF-16/UTF-32 with or without BOM) and normalize encoding."""
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        text = data.decode("utf-32")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig")
    if data.startswith(
        (b"\x00\x00\x00<", b"\x00\x00\x00 ", b"\x00\x00\x00\t", b"\x00\x00\x00\r", b"\x00\x00\x00\n")
    ):
        text = data.decode("utf-32-be")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    if data.startswith(
        (b"<\x00\x00\x00", b" \x00\x00\x00", b"\t\x00\x00\x00", b"\r\x00\x00\x00", b"\n\x00\x00\x00")
    ):
        text = data.decode("utf-32-le")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    if len(data) >= 2 and data[0] == 0 and data[1] != 0:
        text = data.decode("utf-16-be")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    if len(data) >= 2 and data[0] != 0 and data[1] == 0:
        text = data.decode("utf-16-le")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    if b"\x00" in data[:64] and len(data) >= 4:
        sample = data[:64]
        even_zeros = sum(1 for b in sample[0::2] if b == 0)
        odd_zeros = sum(1 for b in sample[1::2] if b == 0)
        if even_zeros > odd_zeros:
            text = data.decode("utf-16-be")
            return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
        if odd_zeros > even_zeros:
            text = data.decode("utf-16-le")
            return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        head = data[:256].decode("ascii", errors="ignore")
        enc_match = _XML_ENCODING_RE.search(head)
        encoding = enc_match.group(2).strip() if enc_match else "latin-1"
        try:
            text = data.decode(encoding, errors="strict")
        except (LookupError, UnicodeDecodeError):
            text = data.decode("latin-1")
        return _XML_ENCODING_RE.sub(r"\1UTF-8\3", text, count=1)


def _parse_xml(data: bytes) -> tuple[ET.Element, bytes | None]:
    """Parse XML safely (decoding before rejecting `<!ENTITY`) and preserve any `<!DOCTYPE ...>`."""
    text = _decode_xml_bytes(data)
    if "<!ENTITY" in text.upper():
        raise ValueError("Refusing to parse XML with <!ENTITY declarations")
    doctype_match = _DOCTYPE_TEXT_RE.search(text[:1024])
    doctype = doctype_match.group(0).encode("utf-8") if doctype_match is not None else None
    root = ET.fromstring(text.encode("utf-8"))  # noqa: S314 — entity declarations rejected above
    return root, doctype


def _has_attr_in_ns(root: ET.Element, ns_uri: str) -> bool:
    prefix = f"{{{ns_uri}}}"
    return any(attr.startswith(prefix) for elem in root.iter() for attr in elem.attrib)


def _serialize_xhtml(root: ET.Element, doctype: bytes | None = None) -> bytes:
    """Serialize chapter XHTML with clean default XHTML namespace and `epub:` prefix."""
    ET.register_namespace("", XHTML_NS)
    ET.register_namespace("epub", EPUB_NS)
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if doctype is not None:
        match = _XML_DECL_RE.match(xml_bytes)
        if match is not None:
            head = match.group(1)
            rest = xml_bytes[match.end() :]
            sep = b"" if head.endswith(b"\n") else b"\n"
            xml_bytes = head + sep + doctype + b"\n" + rest
        else:
            xml_bytes = doctype + b"\n" + xml_bytes
    return xml_bytes + (b"\n" if not xml_bytes.endswith(b"\n") else b"")


def _serialize_opf(opf_root: ET.Element) -> bytes:
    """Serialize `content.opf` with clean default OPF namespace and `dc:`/`dcterms:` prefixes."""
    if _has_attr_in_ns(opf_root, OPF_NS):
        ET.register_namespace("opf", OPF_NS)
    else:
        ET.register_namespace("", OPF_NS)
    ET.register_namespace("dc", DC_NS)
    ET.register_namespace("dcterms", DCTERMS_NS)
    xml_bytes = ET.tostring(opf_root, encoding="utf-8", xml_declaration=True)
    return xml_bytes + (b"\n" if not xml_bytes.endswith(b"\n") else b"")


def _find_opf_path(zf: zipfile.ZipFile) -> str:
    try:
        container_bytes = zf.read("META-INF/container.xml")
    except KeyError as exc:
        raise ValueError("Invalid EPUB: missing META-INF/container.xml") from exc
    root, _ = _parse_xml(container_bytes)
    for elem in root.iter():
        if _local_name(elem.tag) == "rootfile":
            full_path = (elem.attrib.get("full-path") or "").strip()
            if full_path:
                return _assert_safe_zip_path(
                    full_path, context="container.xml rootfile full-path"
                )
    raise ValueError("Invalid EPUB: no <rootfile full-path=...> found in META-INF/container.xml")


def _resolve_href_to_zip_path(base_dir: str, href: str) -> str:
    raw = (href or "").strip()
    parts = urlsplit(raw)
    if parts.scheme or parts.netloc:
        raise ValueError(f"Unsafe EPUB href (external URI): {href!r}")
    path_part = unquote(parts.path)
    if not path_part:
        raise ValueError(f"Unsafe EPUB href (empty path): {href!r}")
    if "\x00" in path_part or "\\" in path_part:
        raise ValueError(f"Unsafe EPUB href (backslash or NUL byte): {href!r}")
    if path_part.startswith("/") or (
        len(path_part) >= 2 and path_part[1] == ":" and path_part[0].isalpha()
    ):
        raise ValueError(f"Unsafe EPUB href (absolute path): {href!r}")
    if base_dir:
        safe_base = _assert_safe_zip_path(base_dir, context="EPUB base directory")
        joined = posixpath.join(safe_base, path_part)
    else:
        joined = path_part
    return _assert_safe_zip_path(
        joined,
        allow_dotdot_resolution=True,
        context="EPUB href",
    )


def _resolve_chapter_zip_path(
    opf_dir: str,
    source_resource_path: str,
    zip_names: set[str],
) -> str | None:
    """Resolve `section.source_resource_path` to an existing chapter entry inside the EPUB."""
    raw = (source_resource_path or "").strip()
    if not raw:
        return None
    norm = _assert_safe_zip_path(raw, context="chapter resource path")
    unquoted = _assert_safe_zip_path(unquote(raw), context="chapter resource path")

    candidates: list[str] = []
    if opf_dir:
        safe_opf_dir = _assert_safe_zip_path(opf_dir, context="OPF directory")
        candidates.append(
            _assert_safe_zip_path(
                posixpath.join(safe_opf_dir, norm), context="chapter resource path"
            )
        )
    candidates.append(norm)
    if opf_dir:
        candidates.append(
            _assert_safe_zip_path(
                posixpath.join(safe_opf_dir, unquoted), context="chapter resource path"
            )
        )
    candidates.append(unquoted)

    for candidate in candidates:
        if candidate in zip_names:
            return candidate
    return None


def _sanitize_ncname_suffix(raw: str) -> str:
    cleaned = _NCNAME_UNSAFE_RE.sub("-", raw.strip()).strip("-")
    return cleaned or "img"


def _allocate_manifest_id(raw_hint: str, existing_ids: set[str]) -> str:
    """Build a unique XML NCName id prefixed with `lg-ill-`."""
    base_id = f"lg-ill-{_sanitize_ncname_suffix(raw_hint)}"
    if base_id not in existing_ids:
        existing_ids.add(base_id)
        return base_id
    counter = 2
    while f"{base_id}-{counter}" in existing_ids:
        counter += 1
    unique_id = f"{base_id}-{counter}"
    existing_ids.add(unique_id)
    return unique_id


def _allocate_image_filename(
    preferred_filename: str | None,
    moment_id: str,
    detected_ext: str,
    *,
    opf_dir: str,
    used_zip_paths: set[str],
    used_manifest_hrefs: set[str],
) -> tuple[str, str, str]:
    """Allocate unique `(filename, opf_rel_href, zip_path)` under `{opf_dir}/images/`."""
    valid_exts = {".jpg", ".jpeg"} if detected_ext == ".jpg" else {detected_ext}
    if preferred_filename and preferred_filename.strip():
        base_name = posixpath.basename(preferred_filename.strip().replace("\\", "/"))
        stem, raw_ext = posixpath.splitext(base_name)
        safe_stem = _FILENAME_UNSAFE_RE.sub("-", stem).strip(".-") or _sanitize_ncname_suffix(
            moment_id
        )
        ext = raw_ext.lower() if raw_ext.lower() in valid_exts else detected_ext
    else:
        safe_stem = _sanitize_ncname_suffix(moment_id)
        ext = detected_ext

    counter = 1
    while True:
        filename = f"{safe_stem}{ext}" if counter == 1 else f"{safe_stem}-{counter}{ext}"
        opf_rel_href = f"images/{filename}"
        zip_path = _assert_safe_zip_path(
            posixpath.join(opf_dir, opf_rel_href) if opf_dir else opf_rel_href,
            context="embedded image ZIP path",
        )
        if zip_path not in used_zip_paths and opf_rel_href not in used_manifest_hrefs:
            used_zip_paths.add(zip_path)
            used_manifest_hrefs.add(opf_rel_href)
            return filename, opf_rel_href, zip_path
        counter += 1


def _extract_source_text(elem: ET.Element) -> str:
    """Extract plain source text from `<p class="lg-src">` or heading, skipping footnote markers."""
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    epub_type_attr = f"{{{EPUB_NS}}}type"
    for child in elem:
        tag = _local_name(child.tag).lower()
        classes = set((child.attrib.get("class") or "").split())
        epub_types = set((child.attrib.get(epub_type_attr) or "").split())
        if tag == "sup" or (tag == "a" and ("lg-ref" in classes or "noteref" in epub_types)):
            pass
        elif tag == "br":
            parts.append(" ")
        else:
            parts.append(_extract_source_text(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _extract_unit_source_text(unit_div: ET.Element) -> str:
    """Return raw source text of a `<div class="lg-unit ...">` (from `<p class="lg-src">` or `h1-h6`)."""
    for child in unit_div:
        tag = _local_name(child.tag).lower()
        classes = set((child.attrib.get("class") or "").split())
        if tag == "p" and "lg-src" in classes:
            return _extract_source_text(child)
        if tag in _HEADING_TAGS:
            return _extract_source_text(child)
    return ""


def _unit_is_heading(unit_div: ET.Element) -> bool:
    return any(_local_name(child.tag).lower() in _HEADING_TAGS for child in unit_div)


def _collect_unit_groups(root: ET.Element) -> tuple[list[ET.Element], list[list[ET.Element]]]:
    """Collect all `<div class="... lg-unit ...">` elements and group continuation slices (`lg-cont`)."""
    units = [
        elem
        for elem in root.iter()
        if _local_name(elem.tag).lower() == "div"
        and "lg-unit" in (elem.attrib.get("class") or "").split()
    ]
    groups: list[list[ET.Element]] = []
    for unit in units:
        classes = set((unit.attrib.get("class") or "").split())
        if "lg-cont" in classes and groups:
            groups[-1].append(unit)
        else:
            groups.append([unit])
    return units, groups


def _compute_target_block_and_ordinal(
    blocks: Sequence[IllustrationBlockMapping],
    insert_after_block_id: str,
    *,
    units_include_headings: bool,
) -> tuple[IllustrationBlockMapping | None, int | None]:
    """Find `target_block` and its 0-based ordinal among rendered text blocks."""
    target_block = next((b for b in blocks if b.id == insert_after_block_id), None)
    if target_block is None:
        return None, None

    non_empty = [b for b in blocks if (b.text or "").strip()]
    if target_block.type.lower() == "other":
        rendered = non_empty
    elif units_include_headings:
        rendered = [b for b in non_empty if b.type.lower() != "other"]
    else:
        rendered = [b for b in non_empty if b.type.lower() not in {"heading", "other"}]
        if target_block not in rendered:
            rendered = [b for b in non_empty if b.type.lower() != "other"]

    for idx, blk in enumerate(rendered):
        if blk.id == target_block.id:
            return target_block, idx
    return target_block, None


def _match_target_unit(
    root: ET.Element,
    blocks: Sequence[IllustrationBlockMapping],
    insert_after_block_id: str,
) -> tuple[ET.Element | None, str]:
    """Locate target `<div class="lg-unit ...">` for `insert_after_block_id`.

    Returns `(target_unit_or_None, match_strategy)` where `match_strategy` is one of
    `"block_id"`, `"exact"`, `"ordinal"`, or `"section_end"`.
    """
    units, groups = _collect_unit_groups(root)
    if not groups:
        return None, "section_end"

    # Priority 0: Explicit EPUB `data-block-id` / `data-block-ids` anchor match
    # (selecting the last matching unit for split/multi-unit blocks).
    target_id = (insert_after_block_id or "").strip()
    if target_id:
        id_matches = [
            unit
            for unit in units
            if (unit.attrib.get("data-block-id") or "").strip() == target_id
            or target_id in (unit.attrib.get("data-block-ids") or "").split()
        ]
        if id_matches:
            return id_matches[-1], "block_id"

    units_include_headings = any(_unit_is_heading(group[0]) for group in groups)
    target_block, target_ordinal = _compute_target_block_and_ordinal(
        blocks,
        insert_after_block_id,
        units_include_headings=units_include_headings,
    )

    # Priority 1: Exact normalized text match (selecting the last unit of a split block)
    if target_block is not None:
        target_norm = _normalize_text(target_block.text)
        if target_norm:
            group_texts = [
                _normalize_text(" ".join(_extract_unit_source_text(u) for u in g))
                for g in groups
            ]
            exact_group_indices = [
                idx for idx, text in enumerate(group_texts) if text == target_norm
            ]
            if exact_group_indices:
                chosen_idx = (
                    min(exact_group_indices, key=lambda idx: abs(idx - target_ordinal))
                    if target_ordinal is not None
                    else exact_group_indices[0]
                )
                return groups[chosen_idx][-1], "exact"

            # Handle contiguous multi-unit slices without `lg-cont`
            unit_texts = [_normalize_text(_extract_unit_source_text(u)) for u in units]
            for start_idx in range(len(units)):
                if not unit_texts[start_idx] or not target_norm.startswith(unit_texts[start_idx]):
                    continue
                combined = unit_texts[start_idx]
                if combined == target_norm:
                    return units[start_idx], "exact"
                for end_idx in range(start_idx + 1, min(len(units), start_idx + 12)):
                    if not unit_texts[end_idx]:
                        continue
                    combined = f"{combined} {unit_texts[end_idx]}"
                    if combined == target_norm:
                        return units[end_idx], "exact"
                    if not target_norm.startswith(combined):
                        break

            # Handle multi-block verse stanza (`lg-poem`) where block text is one line in the stanza
            if len(target_norm) >= 4:
                poem_matches = [
                    idx
                    for idx, g in enumerate(groups)
                    if "lg-poem" in (g[0].attrib.get("class") or "").split()
                    and target_norm in group_texts[idx]
                ]
                if poem_matches:
                    chosen_idx = (
                        min(poem_matches, key=lambda idx: abs(idx - target_ordinal))
                        if target_ordinal is not None
                        else poem_matches[0]
                    )
                    return groups[chosen_idx][-1], "exact"

    # Priority 2: Ordinal fallback by rendered text-block index
    if target_block is not None and target_ordinal is not None and 0 <= target_ordinal < len(groups):
        return groups[target_ordinal][-1], "ordinal"

    # Priority 3: Safe fallback to end of main section/body
    return None, "section_end"


def _find_illustration_anchor(
    target_unit: ET.Element, parent_map: Mapping[ET.Element, ET.Element]
) -> ET.Element:
    """Use the outermost containing quote or list within the chapter."""
    anchor = target_unit
    current = target_unit
    epub_type_attr = f"{{{EPUB_NS}}}type"
    while (parent := parent_map.get(current)) is not None:
        tag = _local_name(parent.tag).lower()
        if tag == "body" or "chapter" in parent.get(epub_type_attr, "").split():
            break
        if tag in _ILLUSTRATION_CONTAINER_TAGS:
            anchor = parent
        current = parent
    return anchor


def _is_trailing_notes_element(elem: ET.Element) -> bool:
    classes = set((elem.attrib.get("class") or "").split())
    if classes & _TRAILING_NOTE_CLASSES:
        return True
    epub_types = set((elem.attrib.get(f"{{{EPUB_NS}}}type") or "").split())
    return bool(epub_types & _TRAILING_NOTE_EPUB_TYPES)


def _find_main_section_container(root: ET.Element) -> ET.Element:
    """Return the main chapter `<section>` (or `<body>`) for Priority 3 end-of-section fallback."""
    body = next((el for el in root.iter() if _local_name(el.tag).lower() == "body"), None)
    if body is None:
        return root

    epub_type_attr = f"{{{EPUB_NS}}}type"
    chapter_sections: list[ET.Element] = []
    other_sections: list[ET.Element] = []
    for child in body:
        if _local_name(child.tag).lower() != "section":
            continue
        classes = set((child.attrib.get("class") or "").split())
        if "lg-front" in classes or _is_trailing_notes_element(child):
            continue
        epub_types = set((child.attrib.get(epub_type_attr) or "").split())
        if "chapter" in epub_types:
            chapter_sections.append(child)
        else:
            other_sections.append(child)

    if chapter_sections:
        return chapter_sections[-1]
    if other_sections:
        return other_sections[-1]
    return body


def _insert_at_section_end(container: ET.Element, figure: ET.Element) -> None:
    """Insert `figure` at the end of `container`, before any trailing notes block."""
    children = list(container)
    insert_idx = len(children)
    while insert_idx > 0 and _is_trailing_notes_element(children[insert_idx - 1]):
        insert_idx -= 1
    container.insert(insert_idx, figure)


def _detect_alt_lang(text: str) -> str | None:
    """Return `'ru'` only for non-empty text whose letters are exclusively Russian Cyrillic."""
    letters = [ch for ch in unicodedata.normalize("NFC", text) if ch.isalpha()]
    return "ru" if letters and all(_CYRILLIC_RE.fullmatch(ch) for ch in letters) else None


def _lang_attrs(lang: str | None) -> dict[str, str]:
    """Return synchronized `lang` and `xml:lang` attributes when language is known."""
    return {"lang": lang, f"{{{XML_NS}}}lang": lang} if lang else {}


def _build_figure_element(
    rel_img_href: str,
    title_ru: str,
    *,
    caption_text: str = "",
    caption_lang: str | None = None,
    dimensions: tuple[int, int] | None = None,
) -> ET.Element:
    """Build valid EPUB 3 `<figure class="lg-illustration">` in `{XHTML_NS}` with optional `<figcaption>`."""
    clean_title = _clean_xml_text(title_ru).strip()
    clean_caption = _clean_xml_text(caption_text).strip()
    figure = ET.Element(f"{{{XHTML_NS}}}figure", {"class": "lg-illustration"})
    img_attrs: dict[str, str] = {"src": rel_img_href, "alt": clean_title}
    if dimensions is not None:
        width, height = dimensions
        if width > 0 and height > 0:
            img_attrs["width"] = str(width)
            img_attrs["height"] = str(height)
    img_attrs.update(_lang_attrs(_detect_alt_lang(clean_title)))
    ET.SubElement(figure, f"{{{XHTML_NS}}}img", img_attrs)
    if clean_caption:
        figcaption = ET.SubElement(
            figure,
            f"{{{XHTML_NS}}}figcaption",
            {"class": "lg-illustration-caption", **_lang_attrs(caption_lang)},
        )
        figcaption.text = clean_caption
    return figure


def _find_linguary_css_zip_path(
    opf_dir: str,
    opf_root: ET.Element,
    zip_names: set[str],
) -> str | None:
    direct = posixpath.join(opf_dir, "linguary.css") if opf_dir else "linguary.css"
    if direct in zip_names:
        return direct
    for elem in opf_root.iter():
        if _local_name(elem.tag) != "item":
            continue
        if (elem.attrib.get("media-type") or "").strip().lower() != "text/css":
            continue
        href = (elem.attrib.get("href") or "").strip()
        if posixpath.basename(href) == "linguary.css":
            candidate = _resolve_href_to_zip_path(opf_dir, href)
            if candidate in zip_names:
                return candidate
    return None


def _validate_and_read_image(
    image_path_raw: str,
    *,
    allowed_root: Path,
    max_bytes: int,
) -> bytes:
    """Validate image path containment, symlink safety, and size limit before reading bytes."""
    raw = image_path_raw.strip()
    if not raw:
        raise ValueError("Missing image_path in moment")
    if raw.startswith("~"):
        raise ValueError(f"Refusing tilde/home image path: {image_path_raw!r}")

    resolved_root = allowed_root.resolve()
    image_file = Path(raw)
    if not image_file.is_absolute():
        image_file = resolved_root / image_file

    if image_file.is_symlink():
        raise ValueError(f"Refusing symlink image path: {image_file}")
    if not image_file.exists():
        raise FileNotFoundError(f"Image file not found: {image_file}")

    resolved_image = image_file.resolve(strict=True)
    if not resolved_image.is_relative_to(resolved_root):
        raise ValueError(
            f"Refusing image outside allowed root {resolved_root}: {image_path_raw!r}"
        )

    st = resolved_image.stat()
    if not stat.S_ISREG(st.st_mode) or not resolved_image.is_file():
        raise ValueError(f"Image path is not a regular file: {resolved_image}")
    if st.st_size <= 0:
        raise ValueError(f"Empty image file: {resolved_image}")
    if st.st_size > max_bytes:
        raise ValueError(
            f"Image file exceeds maximum allowed size ({st.st_size} > {max_bytes} bytes): "
            f"{resolved_image}"
        )

    with resolved_image.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(
            f"Image file exceeds maximum allowed size (>{max_bytes} bytes): {resolved_image}"
        )
    return data


def _write_epub_atomically(
    *,
    source_epub: Path,
    target_epub: Path,
    updated_files: dict[str, bytes],
    added_files: dict[str, bytes],
) -> None:
    """Reassemble EPUB atomically with `0o644` permissions and media-aware ZIP entries."""
    for name in updated_files:
        _assert_safe_zip_path(name, context="updated ZIP entry")
    for name in added_files:
        _assert_safe_zip_path(name, context="added ZIP entry")

    buf = io.BytesIO()
    with (
        zipfile.ZipFile(source_epub, "r") as zin,
        zipfile.ZipFile(buf, "w") as zout,
    ):
        write_zip_entry(zout, "mimetype", b"application/epub+zip")

        written: set[str] = {"mimetype"}
        for info in zin.infolist():
            raw_name = info.filename
            if raw_name == "mimetype":
                continue
            if info.is_dir() or raw_name.endswith("/"):
                _assert_safe_zip_path(raw_name.rstrip("/"), context="ZIP directory entry")
                continue
            safe_name = _assert_safe_zip_path(raw_name, context="ZIP entry")
            if safe_name in written:
                continue
            payload = updated_files.get(safe_name, zin.read(info))
            write_zip_entry(zout, safe_name, payload)
            written.add(safe_name)

        for name, payload in added_files.items():
            safe_name = _assert_safe_zip_path(name, context="added ZIP entry")
            if safe_name in written:
                continue
            write_zip_entry(zout, safe_name, payload)
            written.add(safe_name)

    write_bytes_atomic(target_epub, buf.getvalue())


def embed_illustrations_into_epub(
    *,
    epub_path: Path | str,
    sections: Mapping[str, IllustrationSectionMapping],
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
    """Embed illustrations from `manifest_path` into `epub_path` using a clean section mapping."""
    if (
        isinstance(max_image_bytes, bool)
        or not isinstance(max_image_bytes, int)
        or max_image_bytes < 1
    ):
        raise ValueError(f"max_image_bytes must be a positive integer, got {max_image_bytes!r}")
    if max_image_dimension is not None and (
        isinstance(max_image_dimension, bool)
        or not isinstance(max_image_dimension, int)
        or max_image_dimension < 1
    ):
        raise ValueError(
            f"max_image_dimension must be a positive integer, got {max_image_dimension!r}"
        )
    if jpeg_quality is not None and (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not (1 <= jpeg_quality <= 100)
    ):
        raise ValueError(f"jpeg_quality must be an integer in 1..100, got {jpeg_quality!r}")

    source_epub = Path(epub_path)
    source_manifest = Path(manifest_path)
    target_epub = Path(output_path) if output_path is not None else source_epub

    if not source_epub.is_file():
        raise FileNotFoundError(f"EPUB not found: {source_epub}")
    if not source_manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {source_manifest}")

    effective_allowed_root = (
        Path(allowed_root).resolve()
        if allowed_root is not None
        else source_manifest.resolve().parent
    )

    manifest_data = json.loads(source_manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest_data, dict):
        raise ValueError("illustrations_manifest.json must be a JSON object")
    moments = manifest_data.get("moments", [])
    if not isinstance(moments, list):
        raise ValueError("illustrations_manifest.json 'moments' must be a list")

    raw_style = style if style is not None else manifest_data.get("style")
    effective_style = (
        validate_illustration_style(raw_style)
        if raw_style is not None
        else DEFAULT_ILLUSTRATION_STYLE
    )
    optimization_warnings: list[str] = []

    def _record_warning(msg: str) -> None:
        optimization_warnings.append(msg)
        if warn_fn is not None:
            warn_fn(msg)

    original_image_bytes_total = 0
    embedded_image_bytes_total = 0
    embedded_items: list[dict[str, Any]] = []
    failed_embeds: list[dict[str, Any]] = []
    updated_files: dict[str, bytes] = {}
    added_files: dict[str, bytes] = {}
    css_updated = False

    with zipfile.ZipFile(source_epub, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename
            if raw_name == "mimetype":
                continue
            if info.is_dir() or raw_name.endswith("/"):
                _assert_safe_zip_path(raw_name.rstrip("/"), context="ZIP directory entry")
                continue
            _assert_safe_zip_path(raw_name, context="ZIP entry")

        zip_names = set(zf.namelist())
        opf_zip_path = _find_opf_path(zf)
        opf_dir = posixpath.dirname(opf_zip_path)
        opf_root, _ = _parse_xml(zf.read(opf_zip_path))

        manifest_el = next(
            (el for el in opf_root if _local_name(el.tag) == "manifest"),
            None,
        )
        if manifest_el is None:
            raise ValueError(f"Invalid OPF {opf_zip_path}: missing <manifest>")

        existing_manifest_ids: set[str] = {
            (el.attrib.get("id") or "").strip()
            for el in manifest_el
            if _local_name(el.tag) == "item" and el.attrib.get("id")
        }
        used_manifest_hrefs: set[str] = {
            posixpath.normpath(unquote((el.attrib.get("href") or "").strip())).lstrip("/")
            for el in manifest_el
            if _local_name(el.tag) == "item" and el.attrib.get("href")
        }
        used_zip_paths = set(zip_names)

        # Cache per-section block lists and per-chapter parsed XHTML trees so multiple moments
        # targeting the same placement anchor accumulate cleanly in manifest order.
        section_blocks_cache: dict[str, tuple[str, tuple[IllustrationBlockMapping, ...]]] = {}
        chapter_trees: dict[str, tuple[ET.Element, bytes | None]] = {}
        chapter_parent_maps: dict[str, dict[ET.Element, ET.Element]] = {}
        chapter_last_inserted: dict[str, dict[ET.Element, ET.Element]] = {}
        modified_chapters: set[str] = set()

        for idx, raw_moment in enumerate(moments):
            if not isinstance(raw_moment, dict):
                failed_embeds.append(
                    {
                        "moment_id": f"index-{idx}",
                        "section_id": "",
                        "error": "Moment entry is not a JSON object",
                    }
                )
                continue

            moment_id = str(raw_moment.get("moment_id") or f"moment-{idx + 1}")
            section_id = str(raw_moment.get("section_id") or "")
            title_ru = str(raw_moment.get("title_ru") or "")
            caption_en = _clean_xml_text(str(raw_moment.get("caption_en") or "")).strip()
            legacy_caption = _clean_xml_text(str(raw_moment.get("caption") or "")).strip()
            caption_text, caption_lang = (
                (caption_en, "en") if caption_en else (legacy_caption, None)
            )
            insert_after_block_id = str(raw_moment.get("insert_after_block_id") or "")
            image_path_raw = str(raw_moment.get("image_path") or "")
            preferred_filename = (
                str(raw_moment["filename"]) if raw_moment.get("filename") else None
            )

            try:
                raw_image_bytes = _validate_and_read_image(
                    image_path_raw,
                    allowed_root=effective_allowed_root,
                    max_bytes=max_image_bytes,
                )
                if optimize_images:
                    raw_moment_style = raw_moment.get("style")
                    moment_style = (
                        validate_illustration_style(raw_moment_style)
                        if raw_moment_style is not None
                        else effective_style
                    )
                    image_label = f"{moment_id} ({Path(image_path_raw).name})"
                    image_bytes, detected_ext, media_type, opt_backend = optimize_image_for_epub(
                        raw_image_bytes,
                        style=moment_style,
                        max_dimension=max_image_dimension,
                        quality=jpeg_quality,
                        warn_fn=_record_warning,
                        label=image_label,
                    )
                else:
                    detected_ext, media_type = detect_image_format(raw_image_bytes)
                    image_bytes = raw_image_bytes
                    opt_backend = "disabled"

                if not section_id:
                    raise ValueError("Missing section_id in moment")
                if section_id not in section_blocks_cache:
                    section_mapping = sections.get(section_id)
                    if (
                        section_mapping is None
                        or not section_mapping.source_resource_path.strip()
                    ):
                        raise ValueError(f"Section {section_id!r} not found in document sections")
                    ordered_blocks = tuple(
                        sorted(section_mapping.blocks, key=lambda block: block.order)
                    )
                    section_blocks_cache[section_id] = (
                        section_mapping.source_resource_path,
                        ordered_blocks,
                    )
                source_resource_path, section_blocks = section_blocks_cache[section_id]

                chapter_zip_path = _resolve_chapter_zip_path(
                    opf_dir, source_resource_path, zip_names
                )
                if chapter_zip_path is None:
                    raise ValueError(
                        f"Chapter XHTML {source_resource_path!r} not found in EPUB"
                    )

                if chapter_zip_path not in chapter_trees:
                    ch_root, ch_doctype = _parse_xml(zf.read(chapter_zip_path))
                    chapter_trees[chapter_zip_path] = (ch_root, ch_doctype)
                    chapter_parent_maps[chapter_zip_path] = {
                        child: parent for parent in ch_root.iter() for child in parent
                    }
                    chapter_last_inserted[chapter_zip_path] = {}

                ch_root, _ = chapter_trees[chapter_zip_path]
                parent_map = chapter_parent_maps[chapter_zip_path]
                last_inserted_map = chapter_last_inserted[chapter_zip_path]

                _filename, opf_rel_href, image_zip_path = _allocate_image_filename(
                    preferred_filename,
                    moment_id,
                    detected_ext,
                    opf_dir=opf_dir,
                    used_zip_paths=used_zip_paths,
                    used_manifest_hrefs=used_manifest_hrefs,
                )
                manifest_id = _allocate_manifest_id(moment_id, existing_manifest_ids)

                chapter_dir = posixpath.dirname(chapter_zip_path)
                rel_img_href = posixpath.relpath(image_zip_path, chapter_dir or ".")
                dimensions = read_image_dimensions(image_bytes)
                figure = _build_figure_element(
                    rel_img_href,
                    title_ru,
                    caption_text=caption_text,
                    caption_lang=caption_lang,
                    dimensions=dimensions,
                )

                target_unit, match_strategy = _match_target_unit(
                    ch_root, section_blocks, insert_after_block_id
                )
                if target_unit is not None and target_unit in parent_map:
                    anchor = _find_illustration_anchor(target_unit, parent_map)
                    previous = last_inserted_map.get(anchor, anchor)
                    parent = parent_map[anchor]
                    siblings = list(parent)
                    parent.insert(siblings.index(previous) + 1, figure)
                    last_inserted_map[anchor] = figure
                else:
                    container = _find_main_section_container(ch_root)
                    _insert_at_section_end(container, figure)
                    match_strategy = "section_end"

                added_files[image_zip_path] = image_bytes
                original_image_bytes_total += len(raw_image_bytes)
                embedded_image_bytes_total += len(image_bytes)
                modified_chapters.add(chapter_zip_path)
                ET.SubElement(
                    manifest_el,
                    f"{{{OPF_NS}}}item",
                    {
                        "id": manifest_id,
                        "href": opf_rel_href,
                        "media-type": media_type,
                    },
                )
                embedded_items.append(
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "chapter_zip_path": chapter_zip_path,
                        "image_zip_path": image_zip_path,
                        "manifest_id": manifest_id,
                        "media_type": media_type,
                        "match_strategy": match_strategy,
                        "optimization_backend": opt_backend,
                        "original_bytes": len(raw_image_bytes),
                        "embedded_bytes": len(image_bytes),
                        "width": dimensions[0] if dimensions is not None else None,
                        "height": dimensions[1] if dimensions is not None else None,
                    }
                )
            except Exception as exc:
                failed_embeds.append(
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "error": str(exc),
                    }
                )

        if embedded_items:
            for chapter_zip_path in modified_chapters:
                ch_root, ch_doctype = chapter_trees[chapter_zip_path]
                updated_files[chapter_zip_path] = _serialize_xhtml(ch_root, ch_doctype)

            updated_files[opf_zip_path] = _serialize_opf(opf_root)

            css_zip_path = _find_linguary_css_zip_path(opf_dir, opf_root, zip_names)
            if css_zip_path is not None:
                css_text = zf.read(css_zip_path).decode("utf-8")
                if not _CSS_ILLUSTRATION_RE.search(css_text):
                    if not css_text:
                        separator = ""
                    elif css_text.endswith("\n\n"):
                        separator = ""
                    elif css_text.endswith("\n"):
                        separator = "\n"
                    else:
                        separator = "\n\n"
                    updated_files[css_zip_path] = (
                        f"{css_text}{separator}{ILLUSTRATION_CSS}"
                    ).encode("utf-8")
                    css_updated = True

    if embedded_items or target_epub.resolve() != source_epub.resolve():
        _write_epub_atomically(
            source_epub=source_epub,
            target_epub=target_epub,
            updated_files=updated_files,
            added_files=added_files,
        )

    return {
        "epub_path": str(target_epub),
        "style": effective_style,
        "images_embedded": len(embedded_items),
        "original_image_bytes": original_image_bytes_total,
        "embedded_image_bytes": embedded_image_bytes_total,
        "embedded": embedded_items,
        "failed_embeds": failed_embeds,
        "optimization_warnings": optimization_warnings,
        "css_updated": css_updated,
    }


class EpubIllustrationEmbedderAdapter:
    """Adapter implementing `EpubIllustrationEmbedder` over EPUB archives and Pillow."""

    def embed(self, request: EmbedIllustrationsRequest) -> EmbedIllustrationsResult:
        """Embed illustrations described by `request` into the target EPUB archive."""
        try:
            summary = embed_illustrations_into_epub(
                epub_path=Path(request.epub_path),
                sections=request.sections,
                manifest_path=Path(request.manifest_path),
                output_path=(
                    Path(request.output_path) if request.output_path is not None else None
                ),
                allowed_root=(
                    Path(request.allowed_root) if request.allowed_root is not None else None
                ),
                max_image_bytes=(
                    request.max_image_bytes
                    if request.max_image_bytes is not None
                    else MAX_ILLUSTRATION_BYTES
                ),
                style=request.style,
                max_image_dimension=request.max_image_dimension,
                jpeg_quality=request.jpeg_quality,
                optimize_images=request.optimize_images,
            )
        except (ValueError, OSError, zipfile.BadZipFile, ET.ParseError) as exc:
            raise EpubIllustrationEmbedError(str(exc)) from exc

        return EmbedIllustrationsResult(
            epub_path=str(summary["epub_path"]),
            style=str(summary["style"]),
            images_embedded=int(summary["images_embedded"]),
            original_image_bytes=int(summary["original_image_bytes"]),
            embedded_image_bytes=int(summary["embedded_image_bytes"]),
            embedded=tuple(
                EmbeddedIllustration(
                    moment_id=str(item["moment_id"]),
                    section_id=str(item["section_id"]),
                    chapter_zip_path=str(item["chapter_zip_path"]),
                    image_zip_path=str(item["image_zip_path"]),
                    manifest_id=str(item["manifest_id"]),
                    media_type=str(item["media_type"]),
                    match_strategy=str(item["match_strategy"]),
                    optimization_backend=str(item["optimization_backend"]),
                    original_bytes=int(item["original_bytes"]),
                    embedded_bytes=int(item["embedded_bytes"]),
                    width=item.get("width"),
                    height=item.get("height"),
                )
                for item in summary["embedded"]
            ),
            failed_embeds=tuple(
                FailedIllustrationEmbed(
                    moment_id=str(item["moment_id"]),
                    section_id=str(item["section_id"]),
                    error=str(item["error"]),
                )
                for item in summary["failed_embeds"]
            ),
            optimization_warnings=tuple(str(w) for w in summary["optimization_warnings"]),
            css_updated=bool(summary["css_updated"]),
        )


__all__ = [
    "DEFAULT_ILLUSTRATION_STYLE",
    "DEFAULT_JPEG_QUALITY",
    "DEFAULT_MAX_IMAGE_DIMENSION",
    "ILLUSTRATION_CSS",
    "MAX_ILLUSTRATION_BYTES",
    "MONOCHROME_ILLUSTRATION_STYLES",
    "STYLE_IMAGE_OPTIMIZATION_PROFILES",
    "VALID_ILLUSTRATION_STYLES",
    "EpubIllustrationEmbedderAdapter",
    "detect_image_format",
    "embed_illustrations_into_epub",
    "optimize_image_for_epub",
    "read_image_dimensions",
    "resolve_image_optimization_profile",
    "validate_illustration_style",
    "write_bytes_atomic",
    "write_zip_entry",
]
