"""Pure-stdlib CLI helper to slice an EPUB 2/3 book down to its first N chapters.

Preserves leading front-matter (optional), CSS/fonts/images, trims `manifest`, `spine`,
EPUB 2 `toc.ncx` (synchronizing `dtb:uid` with OPF `unique-identifier`), EPUB 3
`nav.xhtml` (including nested `<ol>` trees), optionally truncates the last kept chapter
to N leaf paragraphs (`--max-paragraphs-last-chapter`), cleans broken internal links and
`#fragment` anchors across kept XHTML/NCX/nav/guide (`RSC-007` / `RSC-012`), safely handles
EPUB 2 named HTML entities while preserving `<!DOCTYPE ...>`, and writes a valid EPUB
archive with an uncompressed leading `mimetype` entry.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from html.entities import html5 as _HTML5_ENTITIES
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
DCTERMS_NS = "http://purl.org/dc/terms/"
NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"
XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
XML_NS = "http://www.w3.org/XML/1998/namespace"
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

_XML_ID_ATTR = f"{{{XML_NS}}}id"
_XML_LANG_ATTR = f"{{{XML_NS}}}lang"
_XML_PREDEFINED_ENTITIES: frozenset[str] = frozenset({"amp", "lt", "gt", "quot", "apos"})
_HTML_ENTITY_OR_CDATA_RE = re.compile(r"<!\[CDATA\[.*?\]\]>|&([A-Za-z][A-Za-z0-9]*);", re.DOTALL)
_PROLOG_DOCTYPE_RE = re.compile(
    r"^(?:\ufeff)?\s*(?:(?:<\?.*?\?>|<!--.*?-->)\s*)*(<!DOCTYPE\s+[^>\[]+(?:\[[^\]]*\])?\s*>)",
    re.IGNORECASE | re.DOTALL,
)
_XML_ENCODING_RE = re.compile(
    r"(<\?xml\b[^>]*\bencoding\s*=\s*['\"])([^'\"]+)(['\"])",
    re.IGNORECASE,
)
_PARAGRAPH_TAGS: frozenset[str] = frozenset({"p", "blockquote", "li"})
_INLINE_WRAPPER_TAGS: frozenset[str] = frozenset(
    {"span", "i", "em", "b", "strong", "small", "big", "u", "s", "sub", "sup"}
)
_TOC_ITEM_CONTAINER_TAGS: frozenset[str] = frozenset({"li", "p", "div"})
_SPAN_PRESERVED_ATTRS: frozenset[str] = frozenset(
    {"id", _XML_ID_ATTR, "class", "title", "lang", _XML_LANG_ATTR, "dir", "style"}
)
_XHTML_MEDIA_TYPES: frozenset[str] = frozenset({"application/xhtml+xml", "text/html"})

_FRONT_MATTER_LANDMARKS: frozenset[str] = frozenset(
    {
        "cover",
        "titlepage",
        "title-page",
        "halftitlepage",
        "frontmatter",
        "copyright-page",
        "copyright",
        "imprint",
        "colophon",
        "dedication",
        "toc",
        "loi",
        "lot",
        "epigraph",
        "acknowledgments",
        "acknowledgements",
        "preface",
        "foreword",
    }
)
_BODY_START_LANDMARKS: frozenset[str] = frozenset({"bodymatter", "text"})

_FRONT_MATTER_TOKEN_RE = re.compile(
    r"(?:^|[_\-/.\s])("
    r"cover|title(?:page)?|half[_-]?title|copyright|copy|imprint|colophon|"
    r"dedication|ded|toc|contents|nav|navigation|front(?:matter)?|fm\d*|"
    r"epigraph|acknowledg(?:e)?ments?|also[_-]?by|about[_-]?(?:the[_-]?)?author|"
    r"praise|series|maps?|cast|dramatis|preface|foreword|intro(?:duction)?"
    r")(?:$|[_\-/.\s\d])",
    re.IGNORECASE,
)
_CHAPTER_TOKEN_RE = re.compile(
    r"(?:^|[_\-/.\s])(chapter|chap|ch\d+|c\d+|prologue|part\d*|section\d*)(?:$|[_\-/.\s\d])",
    re.IGNORECASE,
)
_HEADING_FRONT_MATTER_RE = re.compile(
    r"^\s*(?:cover|title\s*page|copyright|dedication|table\s+of\s+contents|contents|"
    r"acknowledg(?:e)?ments?|also\s+by|about\s+the\s+author|preface|foreword|epigraph)\s*$",
    re.IGNORECASE,
)
_HEADING_CHAPTER_RE = re.compile(
    r"^\s*(?:chapter\b|prologue\b|part\s+(?:one|two|three|i|1)\b|\d+\s*[.:—–-])",
    re.IGNORECASE,
)


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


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


def _resolve_zip_target(
    base_dir: str,
    href: str,
    *,
    current_zip_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a relative EPUB href to `(normalized_zip_path, fragment)`.

    External URLs (`http://`, `mailto:`, `//...`, etc.) return `(None, None)`.
    Fragment-only references (`#id`) resolve to `(current_zip_path, id)` when
    `current_zip_path` is provided, or `(None, id)` otherwise.
    Rejects absolute paths, backslashes, and `..` traversal escaping the archive root.
    """
    raw = (href or "").strip()
    if not raw:
        return None, None
    parts = urlsplit(raw)
    if parts.scheme or parts.netloc:
        return None, None
    fragment = unquote(parts.fragment) if parts.fragment else None
    path_part = unquote(parts.path)
    if not path_part:
        if fragment and current_zip_path:
            return current_zip_path, fragment
        return None, fragment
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
    normalized = _assert_safe_zip_path(
        joined,
        allow_dotdot_resolution=True,
        context="EPUB href",
    )
    return normalized, fragment


def _resolve_zip_path(base_dir: str, href: str) -> str | None:
    """Resolve a relative EPUB href (stripping `#fragment`/`?query`) to a normalized ZIP path."""
    target_path, _ = _resolve_zip_target(base_dir, href)
    return target_path


def _relative_href(from_dir: str, target_zip_path: str) -> str:
    if not from_dir:
        return target_zip_path
    return posixpath.relpath(target_zip_path, from_dir)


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


def _extract_doctype(data: bytes | str) -> str | None:
    """Extract leading `<!DOCTYPE ...>` declaration from XML/XHTML prolog, if present."""
    text = _decode_xml_bytes(data) if isinstance(data, bytes) else data
    match = _PROLOG_DOCTYPE_RE.match(text)
    return match.group(1) if match else None


def _replace_html_named_entities(text: str) -> str:
    """Substitute standard HTML named entities with numeric hex references.

    Preserves the 5 predefined XML entities (`amp`, `lt`, `gt`, `quot`, `apos`),
    CDATA sections, and unknown entity references.
    """

    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name is None or name in _XML_PREDEFINED_ENTITIES:
            return match.group(0)
        replacement = _HTML5_ENTITIES.get(f"{name};")
        if replacement is None:
            return match.group(0)
        return "".join(f"&#x{ord(ch):x};" for ch in replacement)

    return _HTML_ENTITY_OR_CDATA_RE.sub(_sub, text)


def _parse_xml_with_doctype(
    data: bytes,
    *,
    replace_html_entities: bool = True,
) -> tuple[ET.Element, str | None]:
    """Parse local EPUB XML/XHTML using stdlib ElementTree and preserve its `<!DOCTYPE>`.

    Decodes bytes (including UTF-16/UTF-32/BOM encodings) BEFORE checking for inline
    `<!ENTITY` declarations (XXE protection) and optionally substitutes standard HTML
    named entities (`&nbsp;`, `&mdash;`, etc.) before XML parsing.
    """
    text = _decode_xml_bytes(data)
    if "<!ENTITY" in text.upper():
        raise ValueError("Refusing to parse XML with <!ENTITY declarations")
    doctype = _extract_doctype(text)
    if replace_html_entities:
        text = _replace_html_named_entities(text)
    root = ET.fromstring(text.encode("utf-8"))  # noqa: S314 — stdlib-only skill script
    return root, doctype


def _parse_xml(data: bytes, *, replace_html_entities: bool = True) -> ET.Element:
    """Parse local EPUB XML using stdlib ElementTree, rejecting inline entity declarations."""
    root, _ = _parse_xml_with_doctype(data, replace_html_entities=replace_html_entities)
    return root


def _has_attr_in_ns(root: ET.Element, ns_uri: str) -> bool:
    prefix = f"{{{ns_uri}}}"
    return any(attr.startswith(prefix) for elem in root.iter() for attr in elem.attrib)


def _serialize_xml(
    root: ET.Element,
    *,
    default_ns: str | None = None,
    default_ns_attr_prefix: str = "ns",
    extra_ns: dict[str, str] | None = None,
    doctype: str | None = None,
) -> bytes:
    """Serialize an ElementTree element with valid namespace prefixes and optional `<!DOCTYPE>`."""
    if default_ns:
        if _has_attr_in_ns(root, default_ns):
            # XML attributes do not inherit the default namespace; ElementTree drops the prefix
            # if default_ns is mapped to "", so use an explicit prefix whenever namespaced attrs exist.
            ET.register_namespace(default_ns_attr_prefix, default_ns)
        else:
            ET.register_namespace("", default_ns)
    if extra_ns:
        for prefix, uri in extra_ns.items():
            ET.register_namespace(prefix, uri)
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if doctype:
        decl_end = xml_bytes.find(b"?>")
        if decl_end != -1:
            header = xml_bytes[: decl_end + 2]
            rest = xml_bytes[decl_end + 2 :].lstrip(b"\r\n")
            xml_bytes = header + b"\n" + doctype.encode("utf-8") + b"\n" + rest
        else:
            xml_bytes = doctype.encode("utf-8") + b"\n" + xml_bytes
    return xml_bytes + (b"\n" if not xml_bytes.endswith(b"\n") else b"")


def _collect_element_ids(elem: ET.Element, out: set[str]) -> None:
    """Collect `id`, `xml:id`, and legacy `<a name=...>` identifiers from an element subtree."""
    for node in elem.iter():
        for attr in ("id", _XML_ID_ATTR):
            val = (node.attrib.get(attr) or "").strip()
            if val:
                out.add(val)
        if _local_name(node.tag).lower() == "a":
            anchor_name = (node.attrib.get("name") or "").strip()
            if anchor_name:
                out.add(anchor_name)


def _has_non_empty_text(elem: ET.Element) -> bool:
    return bool("".join(elem.itertext()).strip())


def _is_leaf_text_paragraph(elem: ET.Element) -> bool:
    """Return True for a non-empty leaf paragraph (`<p>`, or `<blockquote>`/`<li>` without nested `<p>`)."""
    tag = _local_name(elem.tag).lower()
    if tag not in _PARAGRAPH_TAGS:
        return False
    if not _has_non_empty_text(elem):
        return False
    for desc in elem.iter():
        if desc is elem:
            continue
        if _local_name(desc.tag).lower() in _PARAGRAPH_TAGS and _has_non_empty_text(desc):
            return False
    return True


def _truncate_last_chapter_paragraphs(root: ET.Element, max_paragraphs: int) -> set[str]:
    """Keep at most `max_paragraphs` leaf text paragraphs in `<body>` and remove all following nodes.

    Counts non-empty leaf `<p>`, and `<blockquote>`/`<li>` only when they do not wrap nested
    text paragraphs (avoiding double-counting). Removes all nodes after the N-th paragraph
    (including late `<h1>`–`<h6>`, `<div>`, `<section>`, etc.) and returns all removed `id`/`xml:id`
    values.
    """
    if isinstance(max_paragraphs, bool) or not isinstance(max_paragraphs, int) or max_paragraphs < 1:
        raise ValueError(f"max_paragraphs must be an integer >= 1, got {max_paragraphs!r}")

    body = next((el for el in root.iter() if _local_name(el.tag).lower() == "body"), None)
    if body is None:
        return set()

    count = 0
    cutoff_reached = False
    removed_ids: set[str] = set()

    def _walk(parent: ET.Element) -> None:
        nonlocal count, cutoff_reached
        for child in list(parent):
            if cutoff_reached:
                _collect_element_ids(child, removed_ids)
                parent.remove(child)
                continue

            if _is_leaf_text_paragraph(child):
                count += 1
                if count >= max_paragraphs:
                    cutoff_reached = True
                    if child.tail and child.tail.strip():
                        child.tail = "\n"
                continue

            if len(child) > 0:
                _walk(child)
                if cutoff_reached and child.tail and child.tail.strip():
                    child.tail = "\n"

    _walk(body)

    if removed_ids:
        surviving_ids: set[str] = set()
        _collect_element_ids(root, surviving_ids)
        removed_ids -= surviving_ids
    return removed_ids


def _is_sole_meaningful_child(parent: ET.Element, child: ET.Element) -> bool:
    if len(parent) != 1 or parent[0] is not child:
        return False
    if parent.text and parent.text.strip():
        return False
    if child.tail and child.tail.strip():
        return False
    return True


def _sanitize_kept_xhtml_links(
    root: ET.Element,
    current_zip_path: str,
    removed_zip_paths: set[str],
    removed_ids_by_path: dict[str, set[str]],
    *,
    newly_removed_ids: set[str] | None = None,
) -> bool:
    """Clean broken `<a href>` links pointing to removed files (`RSC-007`) or fragments (`RSC-012`).

    In inline HTML TOC items (`<li>`/`<p>`/`<div>` where the broken link is the sole meaningful
    content), removes the entire item and any resulting empty `<ul>`/`<ol>` containers.
    In prose or mixed containers, unwraps `<a>` into a `<span>` preserving its text and markup.
    Returns True if `root` was modified.
    """
    xhtml_ns = root.tag[1:].split("}", 1)[0] if root.tag.startswith("{") else ""
    current_dir = posixpath.dirname(current_zip_path)

    def _tag(name: str) -> str:
        return f"{{{xhtml_ns}}}{name}" if xhtml_ns else name

    def _is_broken_href(href: str) -> bool:
        target_path, fragment = _resolve_zip_target(
            current_dir,
            href,
            current_zip_path=current_zip_path,
        )
        if target_path is None:
            return False
        if target_path in removed_zip_paths:
            return True
        return bool(fragment and fragment in removed_ids_by_path.get(target_path, ()))

    parent_map: dict[ET.Element, ET.Element] = {
        child: parent for parent in root.iter() for child in parent
    }

    def _depth(el: ET.Element) -> int:
        d = 0
        cur = parent_map.get(el)
        while cur is not None:
            d += 1
            cur = parent_map.get(cur)
        return d

    broken_links = [
        el
        for el in root.iter()
        if _local_name(el.tag).lower() == "a"
        and el.attrib.get("href")
        and _is_broken_href(el.attrib["href"])
    ]
    if not broken_links:
        return False

    # Process deepest links first so nested TOC sublists collapse before their parent items.
    broken_links.sort(key=_depth, reverse=True)

    modified = False
    removed_elements: set[ET.Element] = set()

    for a_el in broken_links:
        if a_el in removed_elements:
            continue
        a_parent = parent_map.get(a_el)
        if a_parent is None or a_el not in list(a_parent):
            continue

        # Check if this broken link is the sole meaningful content of a TOC item (`<li>`/`<p>`/`<div>`).
        toc_item: ET.Element | None = None
        node = a_el
        while True:
            parent = parent_map.get(node)
            if parent is None or not _is_sole_meaningful_child(parent, node):
                break
            ptag = _local_name(parent.tag).lower()
            if ptag in _INLINE_WRAPPER_TAGS:
                node = parent
                continue
            if ptag in _TOC_ITEM_CONTAINER_TAGS:
                toc_item = parent
            break

        if toc_item is not None:
            item_parent = parent_map.get(toc_item)
            if item_parent is not None and toc_item in list(item_parent):
                if newly_removed_ids is not None:
                    _collect_element_ids(toc_item, newly_removed_ids)
                removed_elements.update(toc_item.iter())
                item_parent.remove(toc_item)
                modified = True

                # Remove any ancestor <ul>/<ol> left without <li> children (invalid in XHTML 1.1 DTD).
                cur: ET.Element | None = item_parent
                while cur is not None and _local_name(cur.tag).lower() in {"ul", "ol"}:
                    if any(_local_name(c.tag).lower() == "li" for c in cur):
                        break
                    cur_parent = parent_map.get(cur)
                    if cur_parent is None or cur not in list(cur_parent):
                        break
                    if newly_removed_ids is not None:
                        _collect_element_ids(cur, newly_removed_ids)
                    removed_elements.update(cur.iter())
                    cur_parent.remove(cur)
                    cur = cur_parent
                continue

        # Prose or mixed context: unwrap <a> into <span> preserving text, children, and safe attrs.
        span_attrib = {k: v for k, v in a_el.attrib.items() if k in _SPAN_PRESERVED_ATTRS}
        span_el = ET.Element(_tag("span"), span_attrib)
        span_el.text = a_el.text
        span_el.tail = a_el.tail
        span_el.extend(list(a_el))
        idx = list(a_parent).index(a_el)
        a_parent.remove(a_el)
        a_parent.insert(idx, span_el)
        parent_map[span_el] = a_parent
        for child in span_el:
            parent_map[child] = span_el
        modified = True

    if modified:
        body = next((el for el in root.iter() if _local_name(el.tag).lower() == "body"), None)
        if body is not None and len(body) == 0 and not (body.text and body.text.strip()):
            fallback_p = ET.SubElement(body, _tag("p"))
            fallback_p.text = "\u00a0"

    return modified


def _find_opf_path(zf: zipfile.ZipFile) -> str:
    try:
        container_bytes = zf.read("META-INF/container.xml")
    except KeyError as exc:
        raise ValueError("Invalid EPUB: missing META-INF/container.xml") from exc
    root = _parse_xml(container_bytes)
    for elem in root.iter():
        if _local_name(elem.tag) == "rootfile":
            full_path = (elem.attrib.get("full-path") or "").strip()
            if full_path:
                return _assert_safe_zip_path(
                    full_path, context="container.xml rootfile full-path"
                )
    raise ValueError("Invalid EPUB: no <rootfile full-path=...> found in META-INF/container.xml")


def _extract_opf_uid(opf_root: ET.Element) -> str | None:
    unique_id_attr = (opf_root.attrib.get("unique-identifier") or "").strip()
    first_identifier: str | None = None
    for elem in opf_root.iter():
        if _local_name(elem.tag) != "identifier":
            continue
        text = "".join(elem.itertext()).strip()
        if not text:
            continue
        if first_identifier is None:
            first_identifier = text
        if unique_id_attr and elem.attrib.get("id") == unique_id_attr:
            return text
    return first_identifier


def _extract_xhtml_heading(xhtml_bytes: bytes) -> str:
    try:
        root = _parse_xml(xhtml_bytes)
    except ET.ParseError:
        return ""
    for wanted in ("h1", "h2", "title"):
        for elem in root.iter():
            if _local_name(elem.tag).lower() == wanted:
                text = " ".join("".join(elem.itertext()).split()).strip()
                if text:
                    return text
    return ""


def _collect_landmarks_and_guide(
    opf_root: ET.Element,
    opf_dir: str,
    nav_bytes: bytes | None,
    nav_dir: str,
) -> tuple[set[str], set[str]]:
    """Return `(front_matter_paths, body_start_paths)` from OPF `<guide>` and EPUB 3 landmarks."""
    front_paths: set[str] = set()
    body_start_paths: set[str] = set()

    for elem in opf_root.iter():
        if _local_name(elem.tag) == "reference":
            ref_type = (elem.attrib.get("type") or "").strip().lower()
            resolved = _resolve_zip_path(opf_dir, elem.attrib.get("href", ""))
            if not resolved:
                continue
            if ref_type in _BODY_START_LANDMARKS:
                body_start_paths.add(resolved)
            elif ref_type in _FRONT_MATTER_LANDMARKS:
                front_paths.add(resolved)

    if nav_bytes:
        try:
            nav_root = _parse_xml(nav_bytes)
        except ET.ParseError:
            nav_root = None
        if nav_root is not None:
            epub_type_attr = f"{{{EPUB_NS}}}type"
            for nav_el in nav_root.iter():
                if _local_name(nav_el.tag) != "nav":
                    continue
                nav_types = set((nav_el.attrib.get(epub_type_attr) or "").lower().split())
                if "landmarks" not in nav_types:
                    continue
                for a_el in nav_el.iter():
                    if _local_name(a_el.tag) != "a":
                        continue
                    a_types = set((a_el.attrib.get(epub_type_attr) or "").lower().split())
                    resolved = _resolve_zip_path(nav_dir, a_el.attrib.get("href", ""))
                    if not resolved:
                        continue
                    if a_types & _BODY_START_LANDMARKS:
                        body_start_paths.add(resolved)
                    elif a_types & _FRONT_MATTER_LANDMARKS:
                        front_paths.add(resolved)

    return front_paths, body_start_paths


def _classify_spine_items(
    spine_entries: list[dict[str, Any]],
    *,
    zf: zipfile.ZipFile,
    front_paths: set[str],
    body_start_paths: set[str],
    nav_zip_path: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split spine entries into `(leading_front_matter, content_chapters)`."""
    if not spine_entries:
        return [], []

    # 1. Explicit bodymatter/text landmark or guide entry gives exact split index.
    for idx, entry in enumerate(spine_entries):
        if entry["zip_path"] in body_start_paths:
            return spine_entries[:idx], spine_entries[idx:]

    # 2. Heuristic scan from start of spine until the first content chapter.
    split_idx = 0
    for idx, entry in enumerate(spine_entries):
        zip_path: str = entry["zip_path"]
        idref: str = entry["idref"]
        href: str = entry["href"]
        linear: str = (entry.get("linear") or "yes").strip().lower()

        if zip_path == nav_zip_path or linear == "no" or zip_path in front_paths:
            split_idx = idx + 1
            continue

        stem = posixpath.splitext(posixpath.basename(href))[0]
        token_probe = f"{idref} {stem}"
        if _CHAPTER_TOKEN_RE.search(token_probe):
            break
        if _FRONT_MATTER_TOKEN_RE.search(token_probe):
            split_idx = idx + 1
            continue

        heading = ""
        try:
            heading = _extract_xhtml_heading(zf.read(zip_path))
        except KeyError:
            heading = ""
        if heading and _HEADING_CHAPTER_RE.search(heading):
            break
        if heading and _HEADING_FRONT_MATTER_RE.search(heading):
            split_idx = idx + 1
            continue
        break

    # Guard: never treat the entire book as front-matter.
    if split_idx >= len(spine_entries):
        return [], list(spine_entries)
    return spine_entries[:split_idx], spine_entries[split_idx:]


def _prune_ncx(
    ncx_bytes: bytes,
    *,
    ncx_dir: str,
    opf_uid: str | None,
    kept_paths: set[str],
    removed_paths: set[str],
    fallback_target_zip_path: str,
    removed_ids_by_path: dict[str, set[str]] | None = None,
) -> tuple[bytes, bool]:
    """Prune removed chapters/fragments from `toc.ncx`, sync `dtb:uid`, and fix `playOrder`/`dtb:depth`."""
    root, doctype = _parse_xml_with_doctype(ncx_bytes)
    ncx_ns = root.tag[1:].split("}", 1)[0] if root.tag.startswith("{") else NCX_NS

    def _tag(name: str) -> str:
        return f"{{{ncx_ns}}}{name}" if ncx_ns else name

    dtb_uid_synced = False
    head = root.find(_tag("head"))
    if opf_uid:
        if head is None:
            head = ET.Element(_tag("head"))
            root.insert(0, head)
        uid_meta = None
        for meta in head.findall(_tag("meta")):
            if meta.attrib.get("name") == "dtb:uid":
                uid_meta = meta
                break
        if uid_meta is None:
            uid_meta = ET.SubElement(head, _tag("meta"), {"name": "dtb:uid", "content": opf_uid})
            dtb_uid_synced = True
        elif uid_meta.attrib.get("content") != opf_uid:
            uid_meta.attrib["content"] = opf_uid
            dtb_uid_synced = True

    def _is_removed(src: str) -> bool:
        target_path, fragment = _resolve_zip_target(ncx_dir, src)
        if target_path is None:
            return False
        if target_path in removed_paths or target_path not in kept_paths:
            return True
        if fragment and removed_ids_by_path and fragment in removed_ids_by_path.get(target_path, ()):
            return True
        return False

    def _prune_navpoints(parent: ET.Element) -> None:
        new_children: list[ET.Element] = []
        for child in list(parent):
            if _local_name(child.tag) != "navPoint":
                new_children.append(child)
                continue
            _prune_navpoints(child)
            content_el = child.find(_tag("content"))
            src = content_el.attrib.get("src", "") if content_el is not None else ""
            if _is_removed(src):
                # Promote any surviving nested navPoints rather than leaving a broken link.
                for grandchild in list(child):
                    if _local_name(grandchild.tag) == "navPoint":
                        new_children.append(grandchild)
            else:
                new_children.append(child)
        parent[:] = new_children

    nav_map = root.find(_tag("navMap"))
    if nav_map is not None:
        _prune_navpoints(nav_map)
        if not any(_local_name(c.tag) == "navPoint" for c in nav_map):
            np = ET.SubElement(nav_map, _tag("navPoint"), {"id": "navPoint-1", "playOrder": "1"})
            lbl = ET.SubElement(np, _tag("navLabel"))
            txt = ET.SubElement(lbl, _tag("text"))
            txt.text = "Start"
            ET.SubElement(
                np,
                _tag("content"),
                {"src": _relative_href(ncx_dir, fallback_target_zip_path)},
            )

        # Renumber playOrder sequentially if any navPoint uses playOrder.
        all_navpoints = list(nav_map.iter(_tag("navPoint")))
        if any("playOrder" in np.attrib for np in all_navpoints):
            for order_idx, np in enumerate(all_navpoints, 1):
                np.attrib["playOrder"] = str(order_idx)

        # Update dtb:depth meta if present.
        def _max_depth(el: ET.Element, depth: int = 0) -> int:
            child_nps = [c for c in el if _local_name(c.tag) == "navPoint"]
            if not child_nps:
                return depth
            return max(_max_depth(c, depth + 1) for c in child_nps)

        if head is not None:
            depth_val = max(1, _max_depth(nav_map))
            for meta in head.findall(_tag("meta")):
                if meta.attrib.get("name") == "dtb:depth":
                    meta.attrib["content"] = str(depth_val)

    page_list = root.find(_tag("pageList"))
    if page_list is not None:
        for pt in list(page_list):
            if _local_name(pt.tag) != "pageTarget":
                continue
            content_el = pt.find(_tag("content"))
            src = content_el.attrib.get("src", "") if content_el is not None else ""
            if _is_removed(src):
                page_list.remove(pt)
        if not any(_local_name(c.tag) == "pageTarget" for c in page_list):
            root.remove(page_list)

    return _serialize_xml(root, default_ns=ncx_ns, doctype=doctype), dtb_uid_synced


def _prune_nav_xhtml(
    nav_bytes: bytes,
    *,
    nav_dir: str,
    kept_paths: set[str],
    removed_paths: set[str],
    fallback_target_zip_path: str,
    nav_zip_path: str | None = None,
    removed_ids_by_path: dict[str, set[str]] | None = None,
) -> bytes:
    """Prune removed chapters/fragments from EPUB 3 `nav.xhtml`, including nested `<ol>` trees."""
    root, doctype = _parse_xml_with_doctype(nav_bytes)
    xhtml_ns = root.tag[1:].split("}", 1)[0] if root.tag.startswith("{") else XHTML_NS

    def _tag(name: str) -> str:
        return f"{{{xhtml_ns}}}{name}" if xhtml_ns else name

    def _is_removed_href(href: str) -> bool:
        target_path, fragment = _resolve_zip_target(
            nav_dir,
            href,
            current_zip_path=nav_zip_path,
        )
        if target_path is None:
            return False
        if target_path in removed_paths or target_path not in kept_paths:
            return True
        if fragment and removed_ids_by_path and fragment in removed_ids_by_path.get(target_path, ()):
            return True
        return False

    def _prune_ol(ol_el: ET.Element) -> bool:
        """Prune `<li>` children recursively; return True if at least one `<li>` remains."""
        for li_el in list(ol_el):
            if _local_name(li_el.tag) != "li":
                continue

            # 1. Prune nested <ol> children first; remove any nested <ol> that becomes empty.
            for child in list(li_el):
                if _local_name(child.tag) == "ol":
                    if not _prune_ol(child):
                        li_el.remove(child)

            has_surviving_ol = any(_local_name(c.tag) == "ol" for c in li_el)
            direct_a = next((c for c in li_el if _local_name(c.tag) == "a"), None)

            if direct_a is not None:
                href = direct_a.attrib.get("href", "")
                if _is_removed_href(href):
                    if has_surviving_ol:
                        # Replace broken <a> heading with a <span> so the nested <ol> stays valid EPUB 3.
                        span_el = ET.Element(_tag("span"))
                        span_el.text = "".join(direct_a.itertext()).strip() or "Section"
                        span_el.tail = direct_a.tail
                        idx = list(li_el).index(direct_a)
                        li_el.remove(direct_a)
                        li_el.insert(idx, span_el)
                    else:
                        ol_el.remove(li_el)
            else:
                # Wrapper <li> (e.g. <span>Part II</span>) with no surviving nested <ol> is invalid in EPUB 3.
                if not has_surviving_ol:
                    ol_el.remove(li_el)

        return any(_local_name(c.tag) == "li" for c in ol_el)

    epub_type_attr = f"{{{EPUB_NS}}}type"

    # Track parent map so empty non-toc <nav> blocks (e.g. landmarks) can be removed cleanly.
    parent_map = {child: parent for parent in root.iter() for child in parent}
    for nav_el in list(root.iter()):
        if _local_name(nav_el.tag) != "nav":
            continue
        nav_types = set((nav_el.attrib.get(epub_type_attr) or "").lower().split())
        is_toc = "toc" in nav_types

        top_ols = [c for c in nav_el if _local_name(c.tag) == "ol"]
        any_remaining = False
        for ol_el in top_ols:
            if _prune_ol(ol_el):
                any_remaining = True
            elif not is_toc:
                nav_el.remove(ol_el)

        if not any_remaining:
            if is_toc:
                ol_el = top_ols[0] if top_ols else ET.SubElement(nav_el, _tag("ol"))
                li_el = ET.SubElement(ol_el, _tag("li"))
                a_el = ET.SubElement(
                    li_el,
                    _tag("a"),
                    {"href": _relative_href(nav_dir, fallback_target_zip_path)},
                )
                a_el.text = "Start"
            else:
                parent = parent_map.get(nav_el)
                if parent is not None:
                    parent.remove(nav_el)

    # Also sanitize any broken links that may appear outside <nav> blocks in nav.xhtml.
    if nav_zip_path:
        _sanitize_kept_xhtml_links(
            root,
            nav_zip_path,
            removed_paths,
            removed_ids_by_path or {},
        )

    return _serialize_xml(
        root,
        default_ns=xhtml_ns,
        extra_ns={"epub": EPUB_NS, "svg": SVG_NS, "xlink": XLINK_NS},
        doctype=doctype,
    )


_ZIP_ENTRY_EXTERNAL_ATTR: int = 0o644 << 16
_STORED_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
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


def _write_sliced_epub_atomically(
    *,
    source_epub: Path,
    target_epub: Path,
    removed_zip_paths: set[str],
    updated_files: dict[str, bytes],
) -> None:
    """Write sliced EPUB to a temp file in `target_epub.parent` and replace atomically."""
    for name in updated_files:
        _assert_safe_zip_path(name, context="updated ZIP entry")

    target_epub.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(target_epub.parent),
        prefix=f".{target_epub.stem}.",
        suffix=".epub.tmp",
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with (
            zipfile.ZipFile(source_epub, "r") as zin,
            zipfile.ZipFile(tmp_path, "w") as out_zf,
        ):
            mime_info = zipfile.ZipInfo("mimetype")
            mime_info.compress_type = zipfile.ZIP_STORED
            mime_info.extra = b""
            mime_info.external_attr = _ZIP_ENTRY_EXTERNAL_ATTR
            out_zf.writestr(mime_info, b"application/epub+zip", compress_type=zipfile.ZIP_STORED)

            written: set[str] = {"mimetype"}
            for info in zin.infolist():
                raw_name = info.filename
                if raw_name == "mimetype":
                    continue
                if info.is_dir() or raw_name.endswith("/"):
                    _assert_safe_zip_path(raw_name.rstrip("/"), context="ZIP directory entry")
                    continue
                safe_name = _assert_safe_zip_path(raw_name, context="ZIP entry")
                if safe_name in removed_zip_paths or safe_name in written:
                    continue
                data = updated_files.get(safe_name)
                if data is None:
                    data = zin.read(info)
                entry_info = zipfile.ZipInfo(safe_name)
                compress_type = (
                    zipfile.ZIP_STORED
                    if posixpath.splitext(safe_name)[1].lower() in _STORED_MEDIA_EXTENSIONS
                    else zipfile.ZIP_DEFLATED
                )
                entry_info.compress_type = compress_type
                entry_info.external_attr = _ZIP_ENTRY_EXTERNAL_ATTR
                out_zf.writestr(entry_info, data, compress_type=compress_type)
                written.add(safe_name)

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target_epub)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def slice_epub(
    input_epub: Path,
    output_epub: Path,
    *,
    max_chapters: int,
    keep_front_matter: bool = True,
    max_paragraphs_last_chapter: int | None = None,
) -> dict[str, Any]:
    """Slice an EPUB 2/3 archive down to optional leading front-matter plus `max_chapters` chapters."""
    if isinstance(max_chapters, bool) or not isinstance(max_chapters, int) or max_chapters < 1:
        raise ValueError(f"max_chapters must be an integer >= 1, got {max_chapters!r}")
    if max_paragraphs_last_chapter is not None and (
        isinstance(max_paragraphs_last_chapter, bool)
        or not isinstance(max_paragraphs_last_chapter, int)
        or max_paragraphs_last_chapter < 1
    ):
        raise ValueError(
            "max_paragraphs_last_chapter must be an integer >= 1, "
            f"got {max_paragraphs_last_chapter!r}"
        )
    input_path = Path(input_epub)
    output_path = Path(output_epub)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input EPUB not found: {input_path}")

    with zipfile.ZipFile(input_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename
            if raw_name == "mimetype":
                continue
            if info.is_dir() or raw_name.endswith("/"):
                _assert_safe_zip_path(raw_name.rstrip("/"), context="ZIP directory entry")
                continue
            _assert_safe_zip_path(raw_name, context="ZIP entry")

        opf_path = _find_opf_path(zf)
        opf_dir = posixpath.dirname(opf_path)
        opf_root, opf_doctype = _parse_xml_with_doctype(zf.read(opf_path))
        opf_ns = opf_root.tag[1:].split("}", 1)[0] if opf_root.tag.startswith("{") else OPF_NS

        def _opf_tag(name: str) -> str:
            return f"{{{opf_ns}}}{name}" if opf_ns else name

        opf_uid = _extract_opf_uid(opf_root)
        manifest = opf_root.find(_opf_tag("manifest"))
        spine = opf_root.find(_opf_tag("spine"))
        if manifest is None or spine is None:
            raise ValueError(f"Invalid OPF {opf_path}: missing <manifest> or <spine>")

        manifest_by_id: dict[str, dict[str, Any]] = {}
        nav_id: str | None = None
        nav_zip_path: str | None = None
        ncx_id: str | None = (spine.attrib.get("toc") or "").strip() or None
        ncx_zip_path: str | None = None

        for item in manifest.findall(_opf_tag("item")):
            item_id = (item.attrib.get("id") or "").strip()
            href = (item.attrib.get("href") or "").strip()
            media_type = (item.attrib.get("media-type") or "").strip().lower()
            props = set((item.attrib.get("properties") or "").split())
            zip_path = _resolve_zip_path(opf_dir, href)
            if not item_id or not zip_path:
                continue
            manifest_by_id[item_id] = {
                "id": item_id,
                "href": href,
                "media_type": media_type,
                "properties": props,
                "zip_path": zip_path,
                "element": item,
            }
            if "nav" in props and nav_id is None:
                nav_id = item_id
                nav_zip_path = zip_path
            if (ncx_id and item_id == ncx_id) or (
                ncx_zip_path is None and media_type == "application/x-dtbncx+xml"
            ):
                ncx_id = item_id
                ncx_zip_path = zip_path

        spine_itemrefs = list(spine.findall(_opf_tag("itemref")))
        spine_entries: list[dict[str, Any]] = []
        for itemref in spine_itemrefs:
            idref = (itemref.attrib.get("idref") or "").strip()
            item_info = manifest_by_id.get(idref)
            if item_info is None:
                continue
            spine_entries.append(
                {
                    "idref": idref,
                    "href": item_info["href"],
                    "zip_path": item_info["zip_path"],
                    "linear": itemref.attrib.get("linear", "yes"),
                    "itemref": itemref,
                }
            )

        zip_namelist = set(zf.namelist())
        nav_bytes = zf.read(nav_zip_path) if (nav_zip_path and nav_zip_path in zip_namelist) else None
        nav_dir = posixpath.dirname(nav_zip_path) if nav_zip_path else ""
        front_paths, body_start_paths = _collect_landmarks_and_guide(
            opf_root, opf_dir, nav_bytes, nav_dir
        )

        front_entries, chapter_entries = _classify_spine_items(
            spine_entries,
            zf=zf,
            front_paths=front_paths,
            body_start_paths=body_start_paths,
            nav_zip_path=nav_zip_path,
        )

        kept_front = list(front_entries) if keep_front_matter else []
        kept_chapters = list(chapter_entries[:max_chapters])
        kept_spine_entries = kept_front + kept_chapters
        if not kept_spine_entries and spine_entries:
            kept_spine_entries = [spine_entries[0]]

        kept_spine_idrefs = {e["idref"] for e in kept_spine_entries}
        removed_spine_entries = [e for e in spine_entries if e["idref"] not in kept_spine_idrefs]

        # Never delete nav or ncx from manifest/ZIP even if keep_front_matter=False.
        protected_ids = {pid for pid in (nav_id, ncx_id) if pid}
        removed_manifest_ids = {
            e["idref"] for e in removed_spine_entries if e["idref"] not in protected_ids
        }
        removed_zip_paths = {
            manifest_by_id[mid]["zip_path"]
            for mid in removed_manifest_ids
            if mid in manifest_by_id
        }

        kept_manifest_paths = {
            info["zip_path"]
            for mid, info in manifest_by_id.items()
            if mid not in removed_manifest_ids
        }

        # Step 1: Optionally truncate the last kept chapter and record removed fragment IDs.
        parsed_xhtml: dict[str, tuple[ET.Element, str | None, bool]] = {}
        removed_ids_by_path: dict[str, set[str]] = {}
        truncated_last_chapter: str | None = None

        if max_paragraphs_last_chapter is not None and kept_chapters:
            last_chapter_path = kept_chapters[-1]["zip_path"]
            if last_chapter_path in zip_namelist:
                last_root, last_doctype = _parse_xml_with_doctype(zf.read(last_chapter_path))
                nodes_before = sum(1 for _ in last_root.iter())
                removed_ids = _truncate_last_chapter_paragraphs(
                    last_root, max_paragraphs_last_chapter
                )
                nodes_after = sum(1 for _ in last_root.iter())
                was_truncated = nodes_after < nodes_before or bool(removed_ids)
                parsed_xhtml[last_chapter_path] = (last_root, last_doctype, was_truncated)
                if was_truncated:
                    truncated_last_chapter = last_chapter_path
                if removed_ids:
                    removed_ids_by_path[last_chapter_path] = removed_ids

        # Step 2: Sanitize broken links (`RSC-007`) and removed `#fragment` anchors (`RSC-012`)
        # in all kept XHTML/HTML manifest documents (front-matter + chapters).
        kept_xhtml_paths: list[str] = []
        seen_xhtml: set[str] = set()
        for mid, info in manifest_by_id.items():
            if mid in removed_manifest_ids:
                continue
            zpath = info["zip_path"]
            if zpath == nav_zip_path or zpath in seen_xhtml or zpath not in zip_namelist:
                continue
            if info["media_type"] in _XHTML_MEDIA_TYPES:
                kept_xhtml_paths.append(zpath)
                seen_xhtml.add(zpath)

        sanitized_xhtml_paths: set[str] = set()
        if removed_zip_paths or removed_ids_by_path:
            for _ in range(3):
                discovered_new_ids = False
                for zpath in kept_xhtml_paths:
                    cached = parsed_xhtml.get(zpath)
                    if cached is None:
                        doc_root, doc_doctype = _parse_xml_with_doctype(zf.read(zpath))
                        was_modified = False
                    else:
                        doc_root, doc_doctype, was_modified = cached

                    newly_removed: set[str] = set()
                    changed = _sanitize_kept_xhtml_links(
                        doc_root,
                        zpath,
                        removed_zip_paths,
                        removed_ids_by_path,
                        newly_removed_ids=newly_removed,
                    )
                    if changed:
                        was_modified = True
                        sanitized_xhtml_paths.add(zpath)
                        if newly_removed:
                            surviving_ids: set[str] = set()
                            _collect_element_ids(doc_root, surviving_ids)
                            newly_removed -= surviving_ids
                            existing_ids = removed_ids_by_path.setdefault(zpath, set())
                            if newly_removed - existing_ids:
                                existing_ids.update(newly_removed)
                                discovered_new_ids = True
                    parsed_xhtml[zpath] = (doc_root, doc_doctype, was_modified)
                if not discovered_new_ids:
                    break

        # Step 3: Prune <spine>, <manifest>, and <guide> (checking both paths & removed fragments).
        for itemref in list(spine.findall(_opf_tag("itemref"))):
            if (itemref.attrib.get("idref") or "").strip() not in kept_spine_idrefs:
                spine.remove(itemref)

        for item in list(manifest.findall(_opf_tag("item"))):
            if (item.attrib.get("id") or "").strip() in removed_manifest_ids:
                manifest.remove(item)

        guide = opf_root.find(_opf_tag("guide"))
        if guide is not None:
            for ref in list(guide.findall(_opf_tag("reference"))):
                target_path, fragment = _resolve_zip_target(opf_dir, ref.attrib.get("href", ""))
                is_broken = bool(
                    target_path
                    and (
                        target_path in removed_zip_paths
                        or (fragment and fragment in removed_ids_by_path.get(target_path, ()))
                    )
                )
                if is_broken:
                    guide.remove(ref)
            if not list(guide):
                opf_root.remove(guide)

        fallback_target = kept_spine_entries[0]["zip_path"]

        updated_files: dict[str, bytes] = {
            opf_path: _serialize_xml(
                opf_root,
                default_ns=opf_ns,
                default_ns_attr_prefix="opf",
                extra_ns={
                    "dc": DC_NS,
                    "dcterms": DCTERMS_NS,
                    "xsi": "http://www.w3.org/2001/XMLSchema-instance",
                },
                doctype=opf_doctype,
            )
        }

        for zpath, (doc_root, doc_doctype, was_modified) in parsed_xhtml.items():
            if not was_modified:
                continue
            doc_ns = doc_root.tag[1:].split("}", 1)[0] if doc_root.tag.startswith("{") else None
            updated_files[zpath] = _serialize_xml(
                doc_root,
                default_ns=doc_ns,
                extra_ns={"epub": EPUB_NS, "svg": SVG_NS, "xlink": XLINK_NS},
                doctype=doc_doctype,
            )

        dtb_uid_synced = False
        if ncx_zip_path and ncx_zip_path in zip_namelist:
            ncx_bytes = zf.read(ncx_zip_path)
            updated_ncx, dtb_uid_synced = _prune_ncx(
                ncx_bytes,
                ncx_dir=posixpath.dirname(ncx_zip_path),
                opf_uid=opf_uid,
                kept_paths=kept_manifest_paths,
                removed_paths=removed_zip_paths,
                fallback_target_zip_path=fallback_target,
                removed_ids_by_path=removed_ids_by_path,
            )
            updated_files[ncx_zip_path] = updated_ncx

        if nav_zip_path and nav_bytes is not None:
            updated_files[nav_zip_path] = _prune_nav_xhtml(
                nav_bytes,
                nav_dir=nav_dir,
                kept_paths=kept_manifest_paths,
                removed_paths=removed_zip_paths,
                fallback_target_zip_path=fallback_target,
                nav_zip_path=nav_zip_path,
                removed_ids_by_path=removed_ids_by_path,
            )

    _write_sliced_epub_atomically(
        source_epub=input_path,
        target_epub=output_path,
        removed_zip_paths=removed_zip_paths,
        updated_files=updated_files,
    )

    removed_chapter_paths = [
        e["zip_path"] for e in chapter_entries[max_chapters:]
    ]
    return {
        "input_epub": str(input_path),
        "output_epub": str(output_path),
        "opf_path": opf_path,
        "kept_front_matter": [e["zip_path"] for e in kept_front],
        "kept_chapters": [e["zip_path"] for e in kept_chapters],
        "removed_chapters": removed_chapter_paths,
        "dtb_uid_synced": dtb_uid_synced,
        "total_spine_before": len(spine_entries),
        "total_spine_after": len(kept_spine_entries),
        "max_paragraphs_last_chapter": max_paragraphs_last_chapter,
        "truncated_last_chapter": truncated_last_chapter,
        "sanitized_xhtml_files": sorted(sanitized_xhtml_paths),
        "removed_fragment_ids_count": sum(len(ids) for ids in removed_ids_by_path.values()),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slice an EPUB 2/3 archive down to its first N chapters (stdlib-only)."
    )
    parser.add_argument("input_epub", type=Path, help="Path to source .epub file")
    parser.add_argument("output_epub", type=Path, help="Path to write sliced .epub file")
    parser.add_argument(
        "--max-chapters",
        type=int,
        required=True,
        help="Maximum number of content chapters to keep (>= 1).",
    )
    parser.add_argument(
        "--keep-front-matter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep leading front-matter items before chapter 1 (default: true).",
    )
    parser.add_argument(
        "--max-paragraphs-last-chapter",
        type=int,
        default=None,
        help="Optional cap on leaf text paragraphs kept in the last chapter (>= 1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    summary = slice_epub(
        parsed.input_epub,
        parsed.output_epub,
        max_chapters=parsed.max_chapters,
        keep_front_matter=bool(parsed.keep_front_matter),
        max_paragraphs_last_chapter=parsed.max_paragraphs_last_chapter,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
