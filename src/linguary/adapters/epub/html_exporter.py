"""Static HTML viewer generator for Linguary EPUB 3 archives."""

from __future__ import annotations

import hashlib
import html
import json
import posixpath
import re
import stat
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from linguary.adapters.epub.images import write_bytes_atomic

_EPUB_TYPE_ATTR = "{http://www.idpf.org/2007/ops}type"
_XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"
_XLINK_HREF_ATTR = "{http://www.w3.org/1999/xlink}href"
_XHTML_TYPES = frozenset({"application/xhtml+xml", "text/html"})
_ASSET_PREFIXES = ("image/", "text/css", "font/", "audio/", "video/")
_ASSET_EXTRA_TYPES = frozenset({"application/vnd.ms-opentype"})
_ASSET_ATTRS: dict[str, tuple[str, ...]] = {
    "img": ("src",),
    "source": ("src",),
    "audio": ("src",),
    "video": ("src", "poster"),
    "object": ("data",),
    "image": ("href",),
}
_EXT_LINK_SCHEMES = frozenset({"http", "https", "mailto", "tel"})
_EXT_ASSET_SCHEMES = frozenset({"http", "https", "data"})
_STRIPPED_TAGS = frozenset({"script", "iframe", "style"})
_CANONICAL_URL_ATTRS = frozenset(
    {
        "href",
        "src",
        "data",
        "poster",
        "action",
        "formaction",
        "srcset",
        "cite",
        "longdesc",
        "background",
    }
)
_STRICT_NAV_URL_ATTRS = frozenset({"action", "formaction"})
_SKIP_TITLE_CLASSES = frozenset(
    {"lg-front", "linguary-previously", "linguary-before-you-read", "lg-speech-guide"}
)
_XML_ENC_RE = re.compile(r"(<\?xml\b[^>]*\bencoding\s*=\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_CTRL_WS_RE = re.compile(r"[\x00-\x1f]+")
_DANGEROUS_DATA_URI_RE = re.compile(
    r"^data\s*:\s*(?:text/html|application/xhtml\+xml)(?:\s*[;,]|$)",
    re.IGNORECASE,
)
_DANGEROUS_DATA_URI_ANYWHERE_RE = re.compile(
    r"data\s*:\s*(?:text/html|application/xhtml\+xml)(?:\s*[;,]|$)",
    re.IGNORECASE,
)
_BOM_ENCODINGS: tuple[tuple[tuple[bytes, ...], str], ...] = (
    ((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"), "utf-32"),
    ((b"\xff\xfe", b"\xfe\xff"), "utf-16"),
    ((b"\x00\x00\x00<", b"\x00\x00\x00 "), "utf-32-be"),
    ((b"<\x00\x00\x00", b" \x00\x00\x00"), "utf-32-le"),
)
_WRAPPER_CSS = (
    ":root { color-scheme: light dark; --lg-muted: color-mix(in srgb, CanvasText 76%, Canvas); }\n"
    'body { max-width: 48rem; margin: 0 auto; padding: 0 1.25rem 4rem; '
    'line-height: 1.65; font-family: Georgia, "Times New Roman", serif; }\n'
    ".lg-html-topbar { position: sticky; top: 0; z-index: 100; display: flex; "
    "flex-wrap: wrap; align-items: center; justify-content: space-between; "
    "gap: 0.75rem; row-gap: 0.4rem; "
    "padding: 0.5rem 0.75rem; margin: 0 -0.75rem 1.25rem; background: Canvas; "
    "border-bottom: 1px solid color-mix(in srgb, currentColor 18%, transparent); "
    "font-family: system-ui, -apple-system, sans-serif; font-size: 0.9rem; }\n"
    ".lg-html-topbar-title { flex: 1; min-width: 0; overflow: hidden; "
    "text-overflow: ellipsis; white-space: nowrap; opacity: 0.8; }\n"
    ".lg-html-toc-menu { position: relative; }\n"
    ".lg-html-toc-menu summary { cursor: pointer; font-weight: 600; list-style: none; }\n"
    ".lg-html-toc-menu ol { position: absolute; left: 0; top: calc(100% + 0.35rem); "
    "min-width: 16rem; max-width: min(85vw, 28rem); max-height: 70vh; overflow: auto; "
    "margin: 0; padding: 0.6rem 0.9rem 0.6rem 2rem; background: Canvas; "
    "border: 1px solid color-mix(in srgb, currentColor 22%, transparent); border-radius: 6px; "
    "box-shadow: 0 4px 16px color-mix(in srgb, currentColor 15%, transparent); }\n"
    ".lg-html-toc-menu li { margin: 0.25rem 0; }\n"
    ".lg-html-top-link { text-decoration: none; padding: 0.15rem 0.45rem; "
    "border: 1px solid color-mix(in srgb, currentColor 22%, transparent); "
    "border-radius: 4px; color: inherit; }\n"
    ".lg-html-tr-toggle { cursor: pointer; flex-shrink: 0; white-space: nowrap; font: inherit; "
    "padding: 0.2rem 0.6rem; border: 1px solid color-mix(in srgb, currentColor 45%, transparent); "
    "border-radius: 4px; background: transparent; color: inherit; }\n"
    '.lg-html-tr-toggle[aria-pressed="true"] { background: CanvasText; color: Canvas; border-color: CanvasText; }\n'
    ".lg-tr-toggle { display: block; cursor: pointer; margin: 0.35em 0 0 1.3em; "
    "padding: 0.2em 0.6em; font-family: system-ui, -apple-system, sans-serif; font-size: 0.8rem; "
    "line-height: 1.4; border: 1px solid color-mix(in srgb, CanvasText 46%, Canvas); "
    "border-radius: 4px; background: transparent; color: var(--lg-muted); }\n"
    ".lg-tr-toggle.lg-tr-toggle-heading { margin-left: 0; }\n"
    '.lg-tr-toggle[aria-expanded="true"] { color: inherit; '
    "border-color: color-mix(in srgb, currentColor 65%, transparent); }\n"
    ".lg-html-tr-toggle:hover, .lg-tr-toggle:hover { border-color: currentColor; }\n"
    ".lg-html-tr-toggle:focus-visible, .lg-tr-toggle:focus-visible, .lg-html-top-link:focus-visible, "
    ".lg-html-toc-menu summary:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }\n"
    ".lg-tr[hidden], .lg-tr-toggle[hidden], .lg-html-tr-toggle[hidden] { display: none !important; }\n"
    ".lg-illustration-caption { color: var(--lg-muted); opacity: 1; }\n"
    ".lg-html-nav { margin: 0 0 2rem; padding: 1rem 1.25rem; "
    "border: 1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius: 6px; }\n"
    ".lg-html-nav h1 { margin: 0 0 0.6rem; font-size: 1.35rem; }\n"
    ".lg-html-nav ol { margin: 0; padding-left: 1.4rem; }\n"
    ".lg-html-nav li { margin: 0.25rem 0; }\n"
    ".lg-html-section { margin: 2.5rem 0; padding-top: 1.5rem; "
    "border-top: 1px solid color-mix(in srgb, currentColor 15%, transparent); "
    "content-visibility: auto; contain-intrinsic-size: auto 1200px; "
    "scroll-margin-top: 5.5rem; }\n"
    ".lg-html-section:first-of-type { border-top: none; padding-top: 0; }\n"
    ".lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 5.5rem; }\n"
    "@media (max-width: 40rem) { "
    ".lg-html-section, .lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 7rem; } }\n"
    ".lg-backref { margin-left: 0.35em; text-decoration: none; font-size: 0.85em; opacity: 0.7; }\n"
    ".lg-backref:hover { opacity: 1; }\n"
)
_VIEWER_JS = (
    "(() => {\n"
    '  const tocMenu = document.querySelector(".lg-html-toc-menu");\n'
    "  if (tocMenu) {\n"
    "    const closeToc = () => {\n"
    "      tocMenu.open = false;\n"
    '      if (typeof tocMenu.removeAttribute === "function") tocMenu.removeAttribute("open");\n'
    "    };\n"
    "    const findTocLink = (node) => {\n"
    "      if (!node) return null;\n"
    '      if (typeof node.closest === "function") return node.closest("a[href]");\n'
    '      if (node.parentElement && typeof node.parentElement.closest === "function") {\n'
    '        return node.parentElement.closest("a[href]");\n'
    "      }\n"
    '      return node.tagName === "A" ? node : null;\n'
    "    };\n"
    '    if (typeof tocMenu.addEventListener === "function") {\n'
    '      tocMenu.addEventListener("click", (event) => {\n'
    "        if (findTocLink(event && event.target)) closeToc();\n"
    "      });\n"
    "    }\n"
    '    if (typeof document.addEventListener === "function") {\n'
    '      document.addEventListener("click", (event) => {\n'
    "        if (!tocMenu.open) return;\n"
    "        const target = event && event.target;\n"
    "        if (target === tocMenu) return;\n"
    '        if (target && typeof tocMenu.contains === "function" && tocMenu.contains(target)) return;\n'
    "        closeToc();\n"
    "      });\n"
    '      document.addEventListener("keydown", (event) => {\n'
    "        if (!tocMenu.open) return;\n"
    '        if (event && (event.key === "Escape" || event.key === "Esc")) {\n'
    "          closeToc();\n"
    '          const summary = typeof tocMenu.querySelector === "function" ? tocMenu.querySelector("summary") : null;\n'
    '          if (summary && typeof summary.focus === "function") summary.focus();\n'
    "        }\n"
    "      });\n"
    "    }\n"
    "  }\n"
    "  const STORAGE_KEY = __STORAGE_KEY__;\n"
    '  const globalBtn = document.querySelector(".lg-html-tr-toggle");\n'
    '  const trs = Array.from(document.querySelectorAll(".lg-tr"));\n'
    "  if (!globalBtn || !trs.length) return;\n"
    "  let seq = 0;\n"
    "  const pairs = trs.map((tr) => {\n"
    "    if (!tr.id) {\n"
    '      while (document.getElementById("lg-tr-" + seq)) seq += 1;\n'
    '      tr.id = "lg-tr-" + seq++;\n'
    "    }\n"
    '    const btn = document.createElement("button");\n'
    '    btn.type = "button";\n'
    '    btn.className = tr.classList.contains("lg-heading-tr") ? "lg-tr-toggle lg-tr-toggle-heading" : "lg-tr-toggle";\n'
    '    btn.lang = "ru";\n'
    "    btn.hidden = true;\n"
    '    btn.setAttribute("aria-expanded", "false");\n'
    '    btn.setAttribute("aria-controls", tr.id);\n'
    '    btn.textContent = "Показать перевод";\n'
    '    btn.addEventListener("click", () => {\n'
    "      const open = tr.hidden;\n"
    "      tr.hidden = !open;\n"
    '      btn.setAttribute("aria-expanded", String(open));\n'
    '      btn.textContent = open ? "Скрыть перевод" : "Показать перевод";\n'
    "    });\n"
    "    tr.before(btn);\n"
    "    return [tr, btn];\n"
    "  });\n"
    "  let hiddenMode = false;\n"
    "  const readHiddenPref = () => {\n"
    "    try {\n"
    '      if (typeof localStorage !== "undefined" && localStorage) return localStorage.getItem(STORAGE_KEY) === "1";\n'
    "    } catch (_) {}\n"
    "    return false;\n"
    "  };\n"
    "  const writeHiddenPref = (hide) => {\n"
    "    try {\n"
    '      if (typeof localStorage !== "undefined" && localStorage) {\n'
    '        if (hide) localStorage.setItem(STORAGE_KEY, "1"); else localStorage.removeItem(STORAGE_KEY);\n'
    "      }\n"
    "    } catch (_) {}\n"
    "  };\n"
    "  const applyMode = (hide, persist) => {\n"
    "    hiddenMode = hide;\n"
    '    globalBtn.setAttribute("aria-pressed", String(hide));\n'
    '    globalBtn.textContent = hide ? "Показать переводы" : "Скрыть переводы";\n'
    "    for (const [tr, btn] of pairs) {\n"
    "      tr.hidden = hide;\n"
    "      btn.hidden = !hide;\n"
    '      btn.setAttribute("aria-expanded", "false");\n'
    '      btn.textContent = "Показать перевод";\n'
    "    }\n"
    "    if (persist) writeHiddenPref(hide);\n"
    "  };\n"
    "  globalBtn.hidden = false;\n"
    "  if (readHiddenPref()) applyMode(true, false);\n"
    '  globalBtn.addEventListener("click", () => applyMode(!hiddenMode, true));\n'
    "})();\n"
)


def _build_storage_key(
    dc_identifier: str, book_title: str, book_lang: str, epub_filename: str
) -> str:
    """Return an ASCII localStorage key scoped to `(dc_identifier, title, lang, epub_file.name)`."""
    payload = json.dumps(
        [dc_identifier, book_title, book_lang, epub_filename],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"lg-html-hide-tr:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _detect_alt_lang(text: str) -> str | None:
    letters = [ch for ch in unicodedata.normalize("NFC", text) if ch.isalpha()]
    return "ru" if letters and all(_CYRILLIC_RE.fullmatch(ch) for ch in letters) else None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _clean(text: str) -> str:
    return " ".join(text.split())


def _is_dangerous_data_uri(value: str) -> bool:
    cleaned = _CTRL_WS_RE.sub("", value).strip()
    return bool(_DANGEROUS_DATA_URI_RE.match(cleaned))


def _contains_dangerous_data_uri(value: str) -> bool:
    cleaned = _CTRL_WS_RE.sub("", value)
    return bool(_DANGEROUS_DATA_URI_ANYWHERE_RE.search(cleaned))


def _safe_zip_path(path: str, *, allow_dotdot: bool = False, ctx: str = "ZIP path") -> str:
    raw = (path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError(f"Unsafe {ctx}: {path!r}")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise ValueError(f"Unsafe {ctx} (absolute path): {path!r}")
    if not allow_dotdot and ".." in raw.split("/"):
        raise ValueError(f"Unsafe {ctx} (path traversal): {path!r}")
    norm = posixpath.normpath(raw).removeprefix("./")
    if not norm or norm in {".", ".."} or norm.startswith(("/", "../")) or "/../" in f"/{norm}/":
        raise ValueError(f"Unsafe {ctx} (path traversal): {path!r}")
    return norm


def _validate_zip(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    entries: dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        if ((info.external_attr >> 16) & 0o170000) == stat.S_IFLNK:
            raise ValueError(f"Refusing EPUB with symlink entry: {info.filename!r}")
        if info.is_dir():
            stripped = info.filename.rstrip("/")
            if stripped:
                _safe_zip_path(stripped, ctx="ZIP directory entry")
            continue
        entries[_safe_zip_path(info.filename, ctx="ZIP entry")] = info
    return entries


def _safe_out_path(output_root: Path, rel_posix: str) -> Path:
    safe_rel = _safe_zip_path(rel_posix, ctx="output asset path")
    target = (output_root / Path(*safe_rel.split("/"))).resolve()
    if target == output_root or not target.is_relative_to(output_root):
        raise ValueError(f"Unsafe output path escaping output_dir: {rel_posix!r}")
    return target


def _decode_xml(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig")
    for prefixes, enc in _BOM_ENCODINGS:
        if data.startswith(prefixes):
            return _XML_ENC_RE.sub(r"\1UTF-8\3", data.decode(enc), count=1)
    if len(data) >= 2 and (data[0] == 0) != (data[1] == 0):
        enc = "utf-16-be" if data[0] == 0 else "utf-16-le"
        return _XML_ENC_RE.sub(r"\1UTF-8\3", data.decode(enc), count=1)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        match = _XML_ENC_RE.search(data[:256].decode("ascii", errors="ignore"))
        try:
            text = data.decode(match.group(2).strip() if match else "latin-1")
        except (LookupError, UnicodeDecodeError):
            text = data.decode("latin-1")
        return _XML_ENC_RE.sub(r"\1UTF-8\3", text, count=1)


def _parse_xml(data: bytes) -> ET.Element:
    text = _decode_xml(data)
    if "<!ENTITY" in text.upper():
        raise ValueError("Refusing to parse XML with <!ENTITY declarations")
    try:
        return ET.fromstring(text.encode("utf-8"))  # noqa: S314 — entity declarations rejected above
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML in EPUB: {exc}") from exc


def _resolve_href(base_dir: str, href: str, *, ctx: str = "EPUB href") -> tuple[str, str]:
    parts = urlsplit((href or "").strip())
    if parts.scheme or parts.netloc:
        raise ValueError(f"Unsafe {ctx} (external URI): {href!r}")
    path_part = unquote(parts.path)
    if not path_part or path_part.startswith("/") or "\\" in path_part or "\x00" in path_part:
        raise ValueError(f"Unsafe {ctx}: {href!r}")
    if len(path_part) >= 2 and path_part[1] == ":" and path_part[0].isalpha():
        raise ValueError(f"Unsafe {ctx} (absolute path): {href!r}")
    joined = (
        posixpath.join(_safe_zip_path(base_dir, ctx="EPUB base"), path_part)
        if base_dir
        else path_part
    )
    return _safe_zip_path(joined, allow_dotdot=True, ctx=ctx), unquote(parts.fragment)


def _asset_url(zip_path: str, fragment: str = "") -> str:
    url = quote(f"assets/{zip_path}", safe="/")
    return f"{url}#{quote(fragment, safe='')}" if fragment else url


def _parse_nav_titles(nav_root: ET.Element, nav_zpath: str) -> dict[str, str]:
    """Extract chapter/section titles from an EPUB 3 `nav.xhtml` TOC, preferring fragment-less links."""
    nav_dir = posixpath.dirname(nav_zpath)
    toc_navs = [
        el
        for el in nav_root.iter()
        if _local(el.tag).lower() == "nav"
        and "toc" in (el.attrib.get(_EPUB_TYPE_ATTR) or "").lower().split()
    ]
    nav_titles: dict[str, str] = {}
    exact_matches: set[str] = set()
    for nav_el in toc_navs:
        for link in nav_el.iter():
            if _local(link.tag).lower() != "a":
                continue
            raw_href = (link.attrib.get("href") or "").strip()
            if not raw_href or raw_href.startswith("#"):
                continue
            parts = urlsplit(raw_href)
            if parts.scheme or parts.netloc:
                continue
            target_zpath, frag = _resolve_href(nav_dir, raw_href, ctx="nav.xhtml href")
            label = _clean("".join(link.itertext()))
            if not label:
                continue
            if not frag:
                if target_zpath not in exact_matches:
                    nav_titles[target_zpath] = label
                    exact_matches.add(target_zpath)
            elif target_zpath not in nav_titles:
                nav_titles[target_zpath] = label
    return nav_titles


def _direct_h1_text(elem: ET.Element) -> str | None:
    """Return cleaned text if `elem` is an `<h1>` or a `<div class="lg-unit">` wrapping an `<h1>`."""
    tag = _local(elem.tag).lower()
    if tag == "h1":
        return _clean("".join(elem.itertext()))
    if tag == "div" and "lg-unit" in (elem.attrib.get("class") or "").split():
        for child in elem:
            if _local(child.tag).lower() == "h1":
                return _clean("".join(child.itertext()))
    return None


def _find_section_heading(root: ET.Element) -> str:
    """Return the first non-empty h1-h3 heading outside chapter-front apparatus blocks.

    Consecutive `<h1>` elements (directly or inside consecutive `<div class="lg-unit">`)
    are joined with `: ` so multi-line chapter titles stay intact when `nav.xhtml` is absent.
    """
    children = list(root)
    for idx, child in enumerate(children):
        if set((child.attrib.get("class") or "").split()) & _SKIP_TITLE_CLASSES:
            continue
        h1_text = _direct_h1_text(child)
        if h1_text is not None:
            parts = [h1_text] if h1_text else []
            nxt = idx + 1
            while nxt < len(children):
                if set((children[nxt].attrib.get("class") or "").split()) & _SKIP_TITLE_CLASSES:
                    break
                nxt_h1 = _direct_h1_text(children[nxt])
                if nxt_h1 is None:
                    break
                if nxt_h1:
                    parts.append(nxt_h1)
                nxt += 1
            if parts:
                return ": ".join(parts)
            continue
        if _local(child.tag).lower() in {"h2", "h3"}:
            heading = _clean("".join(child.itertext()))
            if heading:
                return heading
        nested = _find_section_heading(child)
        if nested:
            return nested
    return ""


def _attach_footnote_backrefs(section_el: ET.Element, *, idx: int) -> None:
    """Attach zero-JS `↩` back-links on footnote `<li>` targets referenced by `.lg-ref`/`noteref`."""
    li_by_id: dict[str, ET.Element] = {}
    used_ids: set[str] = set()
    for el in section_el.iter():
        el_id = (el.attrib.get("id") or "").strip()
        if el_id:
            used_ids.add(el_id)
            if el.tag == "li":
                li_by_id[el_id] = el

    if not li_by_id:
        return

    linked_targets: set[str] = set()
    ref_seq = 1
    for el in section_el.iter():
        if el.tag != "a":
            continue
        classes = set((el.attrib.get("class") or "").split())
        epub_types = set((el.attrib.get("data-epub-type") or "").split())
        if "lg-ref" not in classes and "noteref" not in epub_types:
            continue
        href = (el.attrib.get("href") or "").strip()
        if not href.startswith("#"):
            continue
        target_id = href[1:]
        target_li = li_by_id.get(target_id)
        if target_li is None or target_id in linked_targets:
            continue
        ref_id = (el.attrib.get("id") or "").strip()
        if not ref_id:
            while f"ref-{idx}-{ref_seq}" in used_ids:
                ref_seq += 1
            ref_id = f"ref-{idx}-{ref_seq}"
            ref_seq += 1
            el.attrib["id"] = ref_id
            used_ids.add(ref_id)
        linked_targets.add(target_id)
        if len(target_li):
            last_child = target_li[-1]
            last_child.tail = f"{last_child.tail or ''} "
        else:
            target_li.text = f"{target_li.text or ''} "
        backref = ET.SubElement(
            target_li,
            "a",
            {
                "class": "lg-backref",
                "href": f"#{ref_id}",
                "lang": "ru",
                "aria-label": "Вернуться к тексту",
            },
        )
        backref.text = "↩"


def _rewrite_section(
    body: ET.Element,
    *,
    idx: int,
    zpath: str,
    doc_lang: str,
    entries: dict[str, zipfile.ZipInfo],
    sec_anchors: dict[str, str],
    id_maps: dict[str, dict[str, str]],
    extractable: set[str],
    to_extract: set[str],
) -> tuple[ET.Element, bool]:
    sec_dir = posixpath.dirname(zpath)
    own_ids = id_maps[zpath]
    has_translations = False

    def _walk(elem: ET.Element, *, is_root: bool = False, in_cover: bool = False) -> None:
        nonlocal has_translations
        tag = "section" if is_root else _local(elem.tag).lower()
        if not is_root and tag == "h1":
            tag = "h2"
        elem.tag = tag
        attrs: dict[str, str] = {}
        for key, val in elem.attrib.items():
            if key == _XML_LANG_ATTR:
                attrs.setdefault("lang", val)
            elif key == _EPUB_TYPE_ATTR:
                attrs.setdefault("data-epub-type", val)
            elif key == _XLINK_HREF_ATTR:
                attrs.setdefault("href", val)
            elif "{" not in key:
                key_lower = key.lower()
                if key_lower.startswith("on") or key_lower == "srcdoc":
                    continue
                if key_lower in _CANONICAL_URL_ATTRS:
                    attrs[key_lower] = val
                else:
                    attrs[key] = val

        if is_root:
            attrs["id"] = f"sec-{idx}"
            classes = [c for c in attrs.get("class", "").split() if c != "lg-html-section"]
            attrs["class"] = " ".join(["lg-html-section", *classes])
            if doc_lang and not attrs.get("lang"):
                attrs["lang"] = doc_lang
        elif "id" in attrs and attrs["id"].strip() in own_ids:
            attrs["id"] = own_ids[attrs["id"].strip()]

        elem_classes = set((attrs.get("class") or "").split())
        if "lg-tr" in elem_classes:
            has_translations = True
        epub_types = set((attrs.get("data-epub-type") or "").split())
        child_in_cover = in_cover or "lg-cover" in elem_classes or "cover" in epub_types

        if tag == "a" and "href" in attrs:
            raw = _CTRL_WS_RE.sub("", attrs["href"]).strip()
            if not raw:
                attrs.pop("href", None)
            elif raw.startswith("#"):
                mapped = own_ids.get(unquote(raw[1:]))
                attrs["href"] = f"#{mapped}" if mapped else raw
            else:
                parts = urlsplit(raw)
                scheme = parts.scheme.lower()
                if scheme in _EXT_LINK_SCHEMES:
                    attrs["href"] = raw
                elif scheme or parts.netloc:
                    attrs.pop("href", None)
                else:
                    target, frag = _resolve_href(sec_dir, raw, ctx="HTML link href")
                    if target in sec_anchors:
                        anchor = id_maps.get(target, {}).get(frag) if frag else None
                        attrs["href"] = f"#{anchor or sec_anchors[target]}"
                    elif target in extractable and target in entries:
                        to_extract.add(target)
                        attrs["href"] = _asset_url(target, frag)
                    else:
                        attrs.pop("href", None)

        asset_attr_names = _ASSET_ATTRS.get(tag, ())
        for attr_name in asset_attr_names:
            raw = (attrs.get(attr_name) or "").strip()
            if not raw:
                continue
            cleaned = _CTRL_WS_RE.sub("", raw).strip()
            parts = urlsplit(cleaned)
            scheme = parts.scheme.lower()
            if scheme == "data":
                if _is_dangerous_data_uri(cleaned):
                    attrs.pop(attr_name, None)
                continue
            if scheme in _EXT_ASSET_SCHEMES:
                continue
            if scheme or parts.netloc:
                raise ValueError(f"Unsafe asset URI in <{tag} {attr_name}>: {raw!r}")
            target, frag = _resolve_href(sec_dir, raw, ctx=f"<{tag} {attr_name}>")
            if target in entries:
                to_extract.add(target)
                attrs[attr_name] = _asset_url(target, frag)

        for url_attr in list(attrs):
            if url_attr not in _CANONICAL_URL_ATTRS:
                continue
            if url_attr == "href" and tag == "a":
                continue
            if url_attr in asset_attr_names:
                continue
            val = attrs[url_attr]
            if url_attr == "srcset":
                if _contains_dangerous_data_uri(val):
                    attrs.pop(url_attr, None)
                continue
            cleaned = _CTRL_WS_RE.sub("", val).strip()
            if _is_dangerous_data_uri(cleaned):
                attrs.pop(url_attr, None)
                continue
            scheme = urlsplit(cleaned).scheme.lower()
            if scheme and (
                url_attr in _STRICT_NAV_URL_ATTRS or url_attr == "href"
            ) and scheme not in _EXT_LINK_SCHEMES:
                attrs.pop(url_attr, None)

        if tag == "img":
            if not child_in_cover and not (attrs.get("loading") or "").strip():
                attrs["loading"] = "lazy"
            if not (attrs.get("lang") or "").strip():
                alt_lang = _detect_alt_lang(attrs.get("alt") or "")
                if alt_lang:
                    attrs["lang"] = alt_lang

        elem.attrib.clear()
        elem.attrib.update(attrs)
        prev: ET.Element | None = None
        for child in list(elem):
            if _local(child.tag).lower() in _STRIPPED_TAGS:
                if child.tail:
                    if prev is not None:
                        prev.tail = (prev.tail or "") + child.tail
                    else:
                        elem.text = (elem.text or "") + child.tail
                elem.remove(child)
                continue
            _walk(child, in_cover=child_in_cover)
            prev = child

    _walk(body, is_root=True)
    _attach_footnote_backrefs(body, idx=idx)
    return body, has_translations


def export_epub_to_html(epub_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Export an EPUB archive to a self-contained static HTML bundle (`index.html` + `assets/`)."""
    epub_file = Path(epub_path).expanduser().resolve()
    if not epub_file.is_file():
        raise FileNotFoundError(f"EPUB file not found: {epub_file}")
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_root = out_dir.resolve()

    try:
        zf_ctx = zipfile.ZipFile(epub_file, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid EPUB archive: {exc}") from exc

    with zf_ctx as zf:
        entries = _validate_zip(zf)
        container = entries.get("META-INF/container.xml")
        if container is None:
            raise ValueError("Invalid EPUB: missing META-INF/container.xml")
        opf_path = next(
            (
                _safe_zip_path(el.attrib["full-path"], ctx="container.xml full-path")
                for el in _parse_xml(zf.read(container)).iter()
                if _local(el.tag) == "rootfile" and (el.attrib.get("full-path") or "").strip()
            ),
            "",
        )
        if not opf_path or opf_path not in entries:
            raise ValueError(f"Invalid EPUB: OPF file missing: {opf_path!r}")
        opf_root = _parse_xml(zf.read(entries[opf_path]))
        opf_dir = posixpath.dirname(opf_path)

        raw_title: str | None = None
        raw_lang: str | None = None
        raw_identifier: str | None = None
        fallback_identifier: str | None = None
        unique_id_attr = (opf_root.attrib.get("unique-identifier") or "").strip()
        metadata = next((el for el in opf_root if _local(el.tag) == "metadata"), None)
        if metadata is not None:
            for el in metadata.iter():
                name = _local(el.tag)
                if name == "title" and raw_title is None:
                    raw_title = _clean("".join(el.itertext())) or None
                elif name == "language" and raw_lang is None:
                    raw_lang = _clean("".join(el.itertext())) or None
                elif name == "identifier":
                    ident_val = _clean("".join(el.itertext())) or None
                    if ident_val:
                        if unique_id_attr and (el.attrib.get("id") or "").strip() == unique_id_attr:
                            raw_identifier = ident_val
                        elif fallback_identifier is None:
                            fallback_identifier = ident_val
        book_title = raw_title or epub_file.stem
        book_lang = raw_lang or "en"
        book_identifier = raw_identifier or fallback_identifier or ""

        manifest: dict[str, tuple[str, str]] = {}
        nav_zpath: str | None = None
        manifest_el = next((el for el in opf_root if _local(el.tag) == "manifest"), None)
        if manifest_el is not None:
            for el in manifest_el:
                if _local(el.tag) == "item" and el.attrib.get("id") and el.attrib.get("href"):
                    zpath, _ = _resolve_href(opf_dir, el.attrib["href"], ctx="OPF manifest href")
                    manifest[el.attrib["id"].strip()] = (
                        zpath,
                        (el.attrib.get("media-type") or "").strip(),
                    )
                    if nav_zpath is None and "nav" in (el.attrib.get("properties") or "").split():
                        nav_zpath = zpath

        nav_titles: dict[str, str] = {}
        if nav_zpath is not None and nav_zpath in entries:
            nav_titles = _parse_nav_titles(_parse_xml(zf.read(entries[nav_zpath])), nav_zpath)

        spine = next((el for el in opf_root if _local(el.tag) == "spine"), None)
        if spine is None:
            raise ValueError("Invalid EPUB: missing <spine> in OPF")
        spine_paths: list[str] = []
        skipped_non_linear = 0
        for ref in spine:
            if _local(ref.tag) != "itemref":
                continue
            if (ref.attrib.get("linear") or "").strip().lower() == "no":
                skipped_non_linear += 1
                continue
            item = manifest.get((ref.attrib.get("idref") or "").strip())
            if item is None or item[1].split(";", 1)[0].strip().lower() not in _XHTML_TYPES:
                continue
            if item[0] not in entries:
                raise ValueError(f"Invalid EPUB: spine item missing from archive: {item[0]!r}")
            spine_paths.append(item[0])

        extractable = {
            zp
            for zp, mt in manifest.values()
            if zp in entries
            and (
                (norm_mt := mt.split(";", 1)[0].strip().lower()).startswith(_ASSET_PREFIXES)
                or "font" in norm_mt
                or norm_mt in _ASSET_EXTRA_TYPES
            )
        }
        to_extract = set(extractable)
        css_paths: list[str] = []
        parsed: list[tuple[int, str, str, str, ET.Element]] = []
        sec_anchors: dict[str, str] = {}
        id_maps: dict[str, dict[str, str]] = {}

        for idx, zpath in enumerate(spine_paths):
            doc = _parse_xml(zf.read(entries[zpath]))
            doc_lang = (doc.attrib.get("lang") or doc.attrib.get(_XML_LANG_ATTR) or "").strip()
            sec_dir = posixpath.dirname(zpath)
            head_title, body = "", None
            for child in doc:
                cname = _local(child.tag).lower()
                if cname == "head":
                    for hc in child.iter():
                        hname = _local(hc.tag).lower()
                        if hname == "title" and not head_title:
                            head_title = _clean("".join(hc.itertext()))
                        elif hname == "link" and "stylesheet" in (
                            hc.attrib.get("rel") or ""
                        ).lower().split():
                            href = (hc.attrib.get("href") or "").strip()
                            if href:
                                cz, _ = _resolve_href(sec_dir, href, ctx="stylesheet href")
                                if cz in entries and cz not in css_paths:
                                    css_paths.append(cz)
                                    to_extract.add(cz)
                elif cname == "body":
                    body = child
            body = doc if body is None else body
            sec_anchors[zpath] = f"sec-{idx}"
            imap: dict[str, str] = {}
            if bid := (body.attrib.get("id") or "").strip():
                imap[bid] = f"sec-{idx}"
            for el in body.iter():
                if (
                    el is not body
                    and (oid := (el.attrib.get("id") or "").strip())
                    and oid not in imap
                ):
                    imap[oid] = f"sec-{idx}--{oid}"
            id_maps[zpath] = imap
            title = (
                nav_titles.get(zpath)
                or _find_section_heading(body)
                or head_title
                or f"Section {idx + 1}"
            )
            parsed.append((idx, zpath, title, doc_lang, body))

        for zp, mt in manifest.values():
            if (
                mt.split(";", 1)[0].strip().lower() == "text/css"
                and zp in entries
                and zp not in css_paths
            ):
                if posixpath.basename(zp) == "linguary.css" or not css_paths:
                    css_paths.append(zp)
                    to_extract.add(zp)

        rendered: list[tuple[int, str, str]] = []
        has_translations = False
        for idx, zp, title, doc_lang, body in parsed:
            sec_el, sec_has_tr = _rewrite_section(
                body,
                idx=idx,
                zpath=zp,
                doc_lang=doc_lang,
                entries=entries,
                sec_anchors=sec_anchors,
                id_maps=id_maps,
                extractable=extractable,
                to_extract=to_extract,
            )
            has_translations = has_translations or sec_has_tr
            rendered.append((idx, title, ET.tostring(sec_el, encoding="unicode", method="html")))

        for asset_zip in sorted(to_extract):
            dest = _safe_out_path(output_root, f"assets/{asset_zip}")
            write_bytes_atomic(dest, zf.read(entries[asset_zip]))

    css_urls = [_asset_url(zp) for zp in css_paths]
    css_block = "".join(
        f'  <link rel="stylesheet" href="{html.escape(u, quote=True)}">\n' for u in css_urls
    )
    nav_tags = "\n".join(
        f'      <li><a href="#sec-{i}">{html.escape(t)}</a></li>' for i, t, _ in rendered
    )
    topbar_nav_tags = "\n".join(
        f'        <li><a href="#sec-{i}">{html.escape(t)}</a></li>' for i, t, _ in rendered
    )
    sections_html = "\n".join(body_html for _, _, body_html in rendered)
    escaped_title = html.escape(book_title)
    tr_toggle_html = (
        '    <button type="button" class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>'
        "Скрыть переводы</button>\n"
        if has_translations
        else ""
    )
    storage_key = _build_storage_key(book_identifier, book_title, book_lang, epub_file.name)
    viewer_js = _VIEWER_JS.replace("__STORAGE_KEY__", json.dumps(storage_key))
    script_html = f"  <script>\n{viewer_js}  </script>\n" if has_translations else ""
    index_path = _safe_out_path(output_root, "index.html")
    index_html = (
        f'<!DOCTYPE html>\n<html lang="{html.escape(book_lang, quote=True)}">\n<head>\n'
        '  <meta charset="utf-8">\n  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{escaped_title}</title>\n{css_block}  <style>\n{_WRAPPER_CSS}  </style>\n"
        '</head>\n<body id="top">\n'
        '  <header class="lg-html-topbar">\n'
        '    <details class="lg-html-toc-menu">\n'
        '      <summary lang="ru">Содержание</summary>\n'
        f"      <ol>\n{topbar_nav_tags}\n      </ol>\n"
        "    </details>\n"
        f'    <span class="lg-html-topbar-title">{escaped_title}</span>\n'
        f"{tr_toggle_html}"
        '    <a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>\n'
        "  </header>\n"
        '  <nav class="lg-html-nav" aria-label="Contents">\n'
        f"    <h1>{escaped_title}</h1>\n    <ol>\n{nav_tags}\n    </ol>\n  </nav>\n"
        f"  <main>\n{sections_html}\n  </main>\n{script_html}</body>\n</html>\n"
    )
    write_bytes_atomic(index_path, index_html.encode("utf-8"))
    return {
        "epub_path": str(epub_file),
        "output_dir": str(output_root),
        "index_path": str(index_path),
        "title": book_title,
        "sections_count": len(rendered),
        "skipped_non_linear": skipped_non_linear,
        "assets_count": len(to_extract),
        "stylesheets": css_urls,
    }


__all__ = ["export_epub_to_html"]
