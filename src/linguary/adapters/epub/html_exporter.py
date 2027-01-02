"""Static HTML viewer generator for Linguary EPUB 3 archives."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import posixpath
import re
import stat
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from linguary.adapters.epub.images import write_bytes_atomic

_EPUB_TYPE_ATTR = "{http://www.idpf.org/2007/ops}type"
_XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"
_XLINK_HREF_ATTR = "{http://www.w3.org/1999/xlink}href"
_XHTML_TYPES = frozenset({"application/xhtml+xml", "text/html"})
_INLINE_IMAGE_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif", "image/avif"}
)
_EXT_MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".avif": "image/avif",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".sfnt": "font/sfnt",
}
_INLINE_ASSET_ATTRS: dict[str, tuple[str, ...]] = {
    "img": ("src",),
    "source": ("src",),
    "video": ("poster",),
    "image": ("href",),
}
_NON_INLINE_ASSET_ATTRS: dict[str, tuple[str, ...]] = {
    "audio": ("src",),
    "video": ("src",),
    "object": ("data",),
}
_SVG_INLINE_TAGS = frozenset({"img", "source", "image"})
_EXT_LINK_SCHEMES = frozenset({"http", "https", "mailto", "tel"})
_EXT_HTTP_SCHEMES = frozenset({"http", "https"})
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
_KICKER_SKIP_CLASSES = frozenset({"lg-front", "lg-speech-guide"})
_XML_ENC_RE = re.compile(r"(<\?xml\b[^>]*\bencoding\s*=\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_CTRL_WS_RE = re.compile(r"[\x00-\x1f]+")
_MIME_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*$")
_SAFE_FRAGMENT_RE = re.compile(r"^#[A-Za-z0-9_.:-]+$")
_CLOSE_STYLE_RE = re.compile(r"</style", re.IGNORECASE)
_CSS_ESCAPE_RE = re.compile(r"\\(?:([0-9a-fA-F]{1,6})[ \t\r\n\f]?|\r\n|([\s\S]))")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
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
    ".lg-html-tr-toggle, .lg-html-return-btn { cursor: pointer; flex-shrink: 0; "
    "white-space: nowrap; font: inherit; padding: 0.2rem 0.6rem; "
    "border: 1px solid color-mix(in srgb, currentColor 45%, transparent); "
    "border-radius: 4px; background: transparent; color: inherit; }\n"
    '.lg-html-tr-toggle[aria-pressed="true"] { background: CanvasText; color: Canvas; border-color: CanvasText; }\n'
    ".lg-tr-toggle { display: none; cursor: pointer; margin: 0.35em 0 0 1.3em; "
    "padding: 0.2em 0.6em; font-family: system-ui, -apple-system, sans-serif; font-size: 0.8rem; "
    "line-height: 1.4; border: 1px solid color-mix(in srgb, CanvasText 46%, Canvas); "
    "border-radius: 4px; background: transparent; color: var(--lg-muted); }\n"
    ".lg-tr-toggle.lg-tr-toggle-heading { margin-left: 0; }\n"
    ".lg-unit.lg-poem.lg-poem-stanza { margin-bottom: 1.1em; }\n"
    ".lg-stanza-group > .lg-poem-stanza:last-child { margin-bottom: 0.45em; }\n"
    ".lg-poem-stanza > .lg-src { text-indent: 0; }\n"
    ".lg-poem-stanza > .lg-tr-toggle { margin-top: 0.4em; margin-bottom: 0.5em; }\n"
    ".lg-poem-group > .lg-poem-tr-toggle { margin-top: 0.5em; margin-bottom: 0.7em; }\n"
    '.lg-tr-toggle[aria-expanded="true"] { color: inherit; '
    "border-color: color-mix(in srgb, currentColor 65%, transparent); }\n"
    'html[data-hide-tr="1"] .lg-tr { display: none; }\n'
    'html[data-hide-tr="1"] .lg-html-ref-section .lg-tr { display: block; }\n'
    'html[data-hide-tr="1"] .lg-tr-toggle { display: block; }\n'
    'html[data-hide-tr="1"] .lg-unit.lg-tr-revealed > .lg-tr, '
    'html[data-hide-tr="1"] .lg-poem-group.lg-tr-revealed .lg-tr, '
    'html[data-hide-tr="1"] .lg-tr.lg-tr-revealed { display: block; }\n'
    ".lg-html-tr-toggle:hover, .lg-html-return-btn:hover, .lg-tr-toggle:hover { border-color: currentColor; }\n"
    ".lg-html-tr-toggle:focus-visible, .lg-html-return-btn:focus-visible, "
    ".lg-tr-toggle:focus-visible, .lg-html-top-link:focus-visible, "
    ".lg-html-toc-menu summary:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }\n"
    ".lg-tr[hidden], .lg-tr-toggle[hidden], .lg-html-tr-toggle[hidden], "
    ".lg-html-return-btn[hidden] { display: none !important; }\n"
    ".lg-illustration-caption { color: var(--lg-muted); opacity: 1; }\n"
    ".lg-chapter-kicker { font-size: 0.95em; font-weight: 600; letter-spacing: 0.06em; "
    "color: var(--lg-muted); margin: 0.6em 0 0.25em; }\n"
    ".lg-html-nav { margin: 0 0 2rem; padding: 1rem 1.25rem; "
    "border: 1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius: 6px; }\n"
    ".lg-html-nav h1 { margin: 0 0 0.6rem; font-size: 1.35rem; }\n"
    ".lg-html-nav ol { margin: 0; padding-left: 1.4rem; }\n"
    ".lg-html-nav li { margin: 0.25rem 0; }\n"
    ".lg-html-nav a > span, .lg-html-toc-menu a > span { display: block; color: var(--lg-muted); }\n"
    ".lg-html-section:focus-visible, .lg-html-section [tabindex]:focus-visible { outline: 2px solid currentColor; outline-offset: 3px; }\n"
    ".lg-html-section { margin: 2.5rem 0; padding-top: 1.5rem; "
    "border-top: 1px solid color-mix(in srgb, currentColor 15%, transparent); "
    "content-visibility: auto; contain-intrinsic-size: auto 1200px; "
    "scroll-margin-top: 5.5rem; }\n"
    ".lg-html-section:first-of-type { border-top: none; padding-top: 0; }\n"
    ".lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 5.5rem; }\n"
    "@media (max-width: 40rem) { "
    ".lg-html-section, .lg-html-section [id], .lg-tr-toggle { scroll-margin-top: 7rem; } }\n"
    "@media print { "
    ".lg-html-topbar, .lg-html-nav, .lg-html-hint, .lg-tr-toggle { display: none !important; } "
    ".lg-html-section { content-visibility: visible; } "
    'html[data-hide-tr="1"] .lg-tr { display: block; } }\n'
)
_NAV_JS = (
    "  const activateButton = (selector) => {\n"
    '    const template = document.querySelector(selector + "-template");\n'
    "    if (!template) return document.querySelector(selector);\n"
    "    const button = template.content.firstElementChild.cloneNode(true);\n"
    "    template.replaceWith(button);\n"
    "    return button;\n"
    "  };\n"
    "  const findClosest = (node, selector) => {\n"
    "    if (!node) return null;\n"
    '    if (typeof node.closest === "function") return node.closest(selector);\n'
    '    return node.parentElement && typeof node.parentElement.closest === "function"\n'
    "      ? node.parentElement.closest(selector)\n"
    "      : null;\n"
    "  };\n"
    '  const clickedLink = (e) => e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey\n'
    '    ? null : findClosest(e.target, "a[href]");\n'
    '  const tocMenu = document.querySelector(".lg-html-toc-menu");\n'
    '  const navEl = document.querySelector(".lg-html-nav");\n'
    '  const returnBtn = activateButton(".lg-html-return-btn");\n'
    '  const win = globalThis.window;\n'
    '  const header = document.querySelector(".lg-html-topbar");\n'
    '  const focusReading = (el) => {\n'
    '    if (!el) return;\n'
    '    if (el.tabIndex < 0) el.setAttribute("tabindex", "-1");\n'
    '    el.focus({ preventScroll: true });\n'
    '  };\n'
    '  const readingPoint = () => {\n'
    '    const top = header.getBoundingClientRect().bottom;\n'
    '    const intersects = (rect) => rect.top < win.innerHeight && rect.bottom > top;\n'
    '    // Ignore a clipped tail above the next block, but keep a tall block filling the viewport.\n'
    '    const visibleBlock = (el) => {\n'
    '      const rect = el.getBoundingClientRect();\n'
    '      return intersects(rect) && (rect.top >= top || rect.bottom > (top + win.innerHeight) / 2);\n'
    '    };\n'
    '    let section, block;\n'
    '    for (const candidate of document.querySelectorAll(".lg-html-section")) {\n'
    '      if (!intersects(candidate.getBoundingClientRect())) continue;\n'
    '      section ??= candidate;\n'
    '      const blocks = candidate.querySelectorAll(".lg-unit, figure, p:not(.lg-tr), h2, li");\n'
    '      block = Array.from(blocks).find(visibleBlock);\n'
    '      if (block) { section = candidate; break; }\n'
    '    }\n'
    '    section ??= findClosest(document.getElementById(win.location.hash.slice(1)), ".lg-html-section");\n'
    '    if (!section || section.classList.contains("lg-html-ref-section")) return null;\n'
    '    return { section, block, offset: block?.getBoundingClientRect().top, y: win.scrollY };\n'
    '  };\n'
    '  let saved = null;\n'
    '  const hideReturn = () => { saved = null; returnBtn.hidden = true; };\n'
    '  const handleLink = (link) => {\n'
    '    if (!link || !returnBtn) return;\n'
    '    const hash = link.getAttribute("href");\n'
    '    if (!hash.startsWith("#")) return;\n'
    '    const target = document.getElementById(hash.slice(1));\n'
    '    const isRef = link.getAttribute("data-lg-ref-target") === "1" || findClosest(target, ".lg-html-ref-section");\n'
    '    if (!isRef && findClosest(link, "main")) return;\n'
    '    if (isRef) {\n'
    '      saved ??= readingPoint();\n'
    '      if (saved) {\n'
    '        saved.destination = hash;\n'
    '        returnBtn.hidden = false;\n'
    '      }\n'
    '    } else hideReturn();\n'
    '    focusReading(target);\n'
    '  };\n'
    '  if (returnBtn) {\n'
    '    const checkDestination = () => {\n'
    '      if (saved && win.location.hash !== saved.destination) hideReturn();\n'
    '    };\n'
    '    win.addEventListener("hashchange", checkDestination);\n'
    '    win.addEventListener("popstate", checkDestination);\n'
    '    document.querySelector(".lg-html-top-link")?.addEventListener("click", hideReturn);\n'
    '    returnBtn.addEventListener("click", () => {\n'
    '      if (!saved) return;\n'
    '      const { section, block, offset, y } = saved;\n'
    '      hideReturn();\n'
    '      win.history.replaceState(win.history.state, "", "#" + section.id);\n'
    '      focusReading(block || section);\n'
    '      if (!block) return win.scrollTo(0, y);\n'
    '      const rect = block.getBoundingClientRect();\n'
    '      const bar = header.getBoundingClientRect().bottom;\n'
    '      const top = offset + rect.height > bar ? offset : bar;\n'
    '      win.scrollTo(0, win.scrollY + rect.top - top);\n'
    '    });\n'
    '  }\n'
    '  const legend = document.querySelector("[data-lg-legend] h2");\n'
    '  const hint = legend && document.createElement("p");\n'
    '  if (hint) {\n'
    '    hint.lang = "ru";\n'
    '    hint.className = "lg-html-hint";\n'
    '    hint.textContent = "Если вы открыли справку из главы, нажмите «← Вернуться», чтобы продолжить с того же места.";\n'
    '    legend.after(hint);\n'
    '  }\n'
    '  if (navEl && typeof navEl.addEventListener === "function") {\n'
    '    navEl.addEventListener("click", (e) => { const link = clickedLink(e); if (link) handleLink(link); });\n'
    "  }\n"
    "  if (tocMenu) {\n"
    "    const closeToc = () => {\n"
    "      tocMenu.open = false;\n"
    '      if (typeof tocMenu.removeAttribute === "function") tocMenu.removeAttribute("open");\n'
    "    };\n"
    '    if (typeof tocMenu.addEventListener === "function") {\n'
    '      tocMenu.addEventListener("click", (e) => {\n'
    "        const link = clickedLink(e);\n"
    "        if (link) { handleLink(link); closeToc(); }\n"
    "      });\n"
    "    }\n"
    '    if (typeof document.addEventListener === "function") {\n'
    '      document.addEventListener("click", (e) => {\n'
    '        const link = clickedLink(e);\n'
    '        if (findClosest(link, "main")) handleLink(link);\n'
    "        if (!tocMenu.open) return;\n"
    "        const t = e && e.target;\n"
    '        if (t === tocMenu || (t && typeof tocMenu.contains === "function" && tocMenu.contains(t))) return;\n'
    "        closeToc();\n"
    "      });\n"
    '      document.addEventListener("keydown", (e) => {\n'
    '        if (!tocMenu.open || !e || (e.key !== "Escape" && e.key !== "Esc")) return;\n'
    "        closeToc();\n"
    '        const s = typeof tocMenu.querySelector === "function" ? tocMenu.querySelector("summary") : null;\n'
    '        if (s && typeof s.focus === "function") s.focus();\n'
    "      });\n"
    "    }\n"
    "  }\n"
)
_TR_TOGGLE_JS = (
    "  const STORAGE_KEY = __STORAGE_KEY__;\n"
    '  const globalBtn = activateButton(".lg-html-tr-toggle");\n'
    "  if (!globalBtn) return;\n"
    '  if (hint) hint.textContent += " Нажмите «Скрыть переводы», чтобы открывать их по одному, или «Показать переводы», чтобы читать всё сразу.";\n'
    "  let buttonsReady = false;\n"
    "  let seq = 0;\n"
    "  const ensureTrId = (tr) => {\n"
    "    if (!tr.id) {\n"
    '      while (document.getElementById("lg-tr-" + seq)) seq += 1;\n'
    '      tr.id = "lg-tr-" + seq++;\n'
    "    }\n"
    "    return tr.id;\n"
    "  };\n"
    "  const toggleLabel = (btn, open) => {\n"
    '    const action = open ? "Скрыть перевод" : "Показать перевод";\n'
    '    if (btn.classList.contains("lg-stanza-tr-toggle")) return action + " куплета";\n'
    '    if (btn.classList.contains("lg-single-poem-tr-toggle") || btn.classList.contains("lg-poem-tr-toggle")) return action + " стиха";\n'
    "    return action;\n"
    "  };\n"
    "  const makeToggleBtn = (cls, controls) => {\n"
    '    const btn = document.createElement("button");\n'
    '    btn.type = "button";\n'
    "    btn.className = cls;\n"
    '    btn.lang = "ru";\n'
    '    btn.setAttribute("aria-expanded", "false");\n'
    '    btn.setAttribute("aria-controls", controls);\n'
    "    btn.textContent = toggleLabel(btn, false);\n"
    "    return btn;\n"
    "  };\n"
    "  const ensureToggleButtons = () => {\n"
    "    if (buttonsReady) return;\n"
    "    buttonsReady = true;\n"
    '    for (const group of Array.from(document.querySelectorAll(".lg-poem-group"))) {\n'
    '      if (findClosest(group, ".lg-html-ref-section")) continue;\n'
    '      const groupTrs = Array.from(group.querySelectorAll(".lg-tr"));\n'
    "      if (!groupTrs.length) continue;\n"
    '      group.appendChild(makeToggleBtn("lg-tr-toggle lg-poem-tr-toggle", groupTrs.map(ensureTrId).join(" ")));\n'
    "    }\n"
    '    for (const tr of Array.from(document.querySelectorAll(".lg-tr"))) {\n'
    '      if (findClosest(tr, ".lg-html-ref-section") || findClosest(tr, ".lg-poem-group")) continue;\n'
    '      const stanza = findClosest(tr, ".lg-poem-stanza");\n'
    '      let cls = "lg-tr-toggle";\n'
    "      if (stanza) {\n"
    '        cls += findClosest(stanza, ".lg-stanza-group") ? " lg-stanza-tr-toggle" : " lg-single-poem-tr-toggle";\n'
    '      } else if (tr.classList.contains("lg-heading-tr")) {\n'
    '        cls += " lg-tr-toggle-heading";\n'
    "      }\n"
    '      tr.before(makeToggleBtn(cls, ensureTrId(tr)));\n'
    "    }\n"
    "  };\n"
    "  const resetRevealed = () => {\n"
    '    Array.from(document.querySelectorAll(".lg-tr-revealed")).forEach((el) => el.classList.remove("lg-tr-revealed"));\n'
    '    Array.from(document.querySelectorAll(\'button.lg-tr-toggle[aria-expanded="true"]\')).forEach((btn) => {\n'
    '      btn.setAttribute("aria-expanded", "false");\n'
    "      btn.textContent = toggleLabel(btn, false);\n"
    "    });\n"
    "  };\n"
    '  const mainEl = document.querySelector("main");\n'
    '  if (mainEl && typeof mainEl.addEventListener === "function") {\n'
    '    mainEl.addEventListener("click", (e) => {\n'
    '      const btn = findClosest(e && e.target, "button.lg-tr-toggle");\n'
    "      if (!btn) return;\n"
    '      const isPoem = btn.classList.contains("lg-poem-tr-toggle");\n'
    '      const target = isPoem ? findClosest(btn, ".lg-poem-group") : document.getElementById(btn.getAttribute("aria-controls") || "");\n'
    "      if (!target) return;\n"
    '      const open = target.classList.toggle("lg-tr-revealed");\n'
    '      btn.setAttribute("aria-expanded", String(open));\n'
    "      btn.textContent = toggleLabel(btn, open);\n"
    "    });\n"
    "  }\n"
    "  const rootEl = document.documentElement;\n"
    "  const setHideAttr = (hide) => {\n"
    "    if (!rootEl) return;\n"
    '    if (rootEl.dataset) { if (hide) rootEl.dataset.hideTr = "1"; else delete rootEl.dataset.hideTr; }\n'
    '    else if (hide && typeof rootEl.setAttribute === "function") rootEl.setAttribute("data-hide-tr", "1");\n'
    '    else if (!hide && typeof rootEl.removeAttribute === "function") rootEl.removeAttribute("data-hide-tr");\n'
    "  };\n"
    "  let hiddenMode = false;\n"
    "  const readHiddenPref = () => {\n"
    '    try { if (typeof localStorage !== "undefined" && localStorage) return localStorage.getItem(STORAGE_KEY) === "1"; } catch (_) {}\n'
    "    return false;\n"
    "  };\n"
    "  const writeHiddenPref = (hide) => {\n"
    '    try { if (typeof localStorage !== "undefined" && localStorage) { if (hide) localStorage.setItem(STORAGE_KEY, "1"); else localStorage.removeItem(STORAGE_KEY); } } catch (_) {}\n'
    "  };\n"
    "  const applyMode = (hide, persist) => {\n"
    "    if (hide) ensureToggleButtons();\n"
    "    resetRevealed();\n"
    "    hiddenMode = hide;\n"
    "    setHideAttr(hide);\n"
    '    globalBtn.setAttribute("aria-pressed", String(hide));\n'
    '    globalBtn.textContent = hide ? "Показать переводы" : "Скрыть переводы";\n'
    "    if (persist) writeHiddenPref(hide);\n"
    "  };\n"
    "  globalBtn.hidden = false;\n"
    "  if (readHiddenPref()) applyMode(true, false);\n"
    '  globalBtn.addEventListener("click", () => applyMode(!hiddenMode, true));\n'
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


def _normalize_inline_mime(
    media_type: str, *, zpath: str = "", allow_svg: bool = True
) -> str | None:
    """Allow only safe image and font MIME types for data: URI inlining."""
    mt = (media_type or "").split(";", 1)[0].strip().lower()
    if not mt and zpath:
        mt = _EXT_MIME_MAP.get(posixpath.splitext(zpath)[1].lower(), "")
    if mt == "image/jpg":
        mt = "image/jpeg"
    if not mt or not _MIME_TOKEN_RE.fullmatch(mt):
        return None
    if mt in _INLINE_IMAGE_TYPES:
        return mt
    if mt == "image/svg+xml":
        return mt if allow_svg else None
    if mt.startswith("font/") or mt == "application/vnd.ms-opentype":
        return mt
    if (
        mt.startswith("application/")
        and "font" in mt
        and not any(bad in mt for bad in ("html", "xml", "script"))
    ):
        return mt
    return None


def _is_safe_data_uri(value: str, *, allow_svg: bool = True) -> bool:
    cleaned = _CTRL_WS_RE.sub("", value).strip()
    if not cleaned.lower().startswith("data:"):
        return False
    header, sep, _ = cleaned[5:].partition(",")
    if not sep:
        return False
    return _normalize_inline_mime(header.split(";", 1)[0], allow_svg=allow_svg) is not None


def _unescape_css(text: str) -> str:
    """Decode CSS backslash escape sequences (CSS Syntax Level 3) for security validation."""

    def _repl(match: re.Match[str]) -> str:
        hex_part = match.group(1)
        if hex_part is not None:
            code = int(hex_part, 16)
            return "\ufffd" if code == 0 or code > 0x10FFFF or 0xD800 <= code <= 0xDFFF else chr(code)
        escaped = match.group(2)
        return "" if escaped in {"\n", "\r", "\f"} else (escaped or "")

    return _CSS_ESCAPE_RE.sub(_repl, text)


def _escape_css_str(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\d ")
        .replace("\n", "\\a ")
    )


def _rewrite_css_url(
    raw_arg: str | None,
    *,
    base_dir: str,
    inline_asset: Callable[[str, bool], str | None],
) -> str:
    if raw_arg is None:
        return "none"
    unescaped = _CTRL_WS_RE.sub("", _unescape_css(raw_arg)).strip()
    if not unescaped:
        return "none"
    if unescaped.startswith("#"):
        return f"url({unescaped})" if _SAFE_FRAGMENT_RE.fullmatch(unescaped) else f'url("{_escape_css_str(unescaped)}")'
    parts = urlsplit(unescaped)
    scheme = parts.scheme.lower()
    if scheme == "data":
        return f'url("{_escape_css_str(unescaped)}")' if _is_safe_data_uri(unescaped, allow_svg=True) else "none"
    if scheme in _EXT_HTTP_SCHEMES:
        return f'url("{_escape_css_str(unescaped)}")'
    if scheme or parts.netloc:
        return "none"
    target, frag = _resolve_href(base_dir, unescaped, ctx="CSS url()")
    data_uri = inline_asset(target, True)
    if data_uri is None:
        return "none"
    full_uri = f"{data_uri}#{quote(frag, safe='')}" if frag else data_uri
    return f"url({full_uri})"


def _advance_css_escape(text: str, pos: int, *, allow_escaped_newline: bool = True) -> int:
    """Advance past a CSS backslash escape starting at `pos` (CSS Syntax Level 3 §4.3.7)."""
    n = len(text)
    p = pos + 1
    if p >= n:
        return n
    if text[p] in _HEX_DIGITS:
        limit = min(n, p + 6)
        while p < limit and text[p] in _HEX_DIGITS:
            p += 1
        if p < n and text[p] in " \t\n":
            p += 1
        return p
    if text[p] == "\n" and not allow_escaped_newline:
        return p
    return p + 1


def _consume_css_string(text: str, pos: int) -> tuple[int, bool]:
    """Consume a CSS string or `<bad-string-token>` starting at `pos`. Returns `(end_pos, closed)`."""
    quote_ch = text[pos]
    pos += 1
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\":
            pos = _advance_css_escape(text, pos, allow_escaped_newline=True)
        elif ch == quote_ch:
            return pos + 1, True
        elif ch == "\n":
            return pos, False
        else:
            pos += 1
    return n, False


def _is_css_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in {"_", "-"} or ord(ch) >= 0x80


def _consume_css_ident(text: str, pos: int) -> int:
    """Consume a CSS identifier (CSS §4.3.11) with backslash/hex escapes."""
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\":
            if pos + 1 < n and text[pos + 1] != "\n":
                pos = _advance_css_escape(text, pos, allow_escaped_newline=False)
                continue
            break
        if _is_css_ident_char(ch):
            pos += 1
            continue
        break
    return pos


def _skip_ws_and_comments(text: str, pos: int, *, allow_paren: bool = True) -> int | None:
    n = len(text)
    while pos < n:
        if text[pos] in " \t\n":
            pos += 1
        elif text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            if not allow_paren and (end == -1 or ")" in text[pos + 2 : end]):
                return None
            pos = n if end == -1 else end + 2
        else:
            break
    return pos


def _consume_balanced_url_discard(text: str, pos: int) -> int:
    """Discard remaining tokens inside a malformed `url(...)` up to its balanced `)`."""
    n, depth = len(text), 0
    while pos < n:
        ch = text[pos]
        if ch == "\\":
            pos = _advance_css_escape(text, pos, allow_escaped_newline=False)
        elif ch in {'"', "'"}:
            pos, _ = _consume_css_string(text, pos)
        elif text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
        elif ch == "(":
            depth += 1
            pos += 1
        elif ch == ")":
            if depth == 0:
                return pos + 1
            depth -= 1
            pos += 1
        else:
            pos += 1
    return n


def _consume_css_url(text: str, pos: int) -> tuple[str | None, int]:
    """Consume CSS `url(...)` starting right after `(`. Returns `(raw_arg_or_None, next_pos)`."""
    n = len(text)
    ws_pos = pos
    while ws_pos < n and text[ws_pos] in " \t\n":
        ws_pos += 1
    probe = _skip_ws_and_comments(text, ws_pos, allow_paren=False)
    if probe is not None and probe < n and text[probe] in {'"', "'"}:
        str_end, closed = _consume_css_string(text, probe)
        if closed:
            tail = _skip_ws_and_comments(text, str_end, allow_paren=(probe == ws_pos))
            if tail is not None and tail < n and text[tail] == ")":
                return text[probe + 1 : str_end - 1], tail + 1
            if probe == ws_pos and tail is not None:
                return None, _consume_balanced_url_discard(text, tail)
        elif probe == ws_pos:
            return None, _consume_balanced_url_discard(text, str_end)
    p, depth, saw_quote = ws_pos, 0, False
    while p < n:
        ch = text[p]
        if ch == "\\":
            p = _advance_css_escape(text, p, allow_escaped_newline=False)
        elif ch in {'"', "'"}:
            saw_quote = True
            p, _ = _consume_css_string(text, p)
        elif ch == "(":
            depth += 1
            p += 1
        elif ch == ")":
            if depth == 0:
                return (None if saw_quote else text[ws_pos:p].strip()), p + 1
            depth -= 1
            p += 1
        else:
            p += 1
    return None, n


def _consume_css_import(text: str, pos: int) -> int:
    """Skip an `@import` rule up to `;`/`{`/`}`/EOF, respecting comments, strings, and `url(...)`."""
    n, depth = len(text), 0
    while pos < n:
        ch = text[pos]
        if text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
        elif ch in {'"', "'"}:
            pos, _ = _consume_css_string(text, pos)
        elif _is_css_ident_char(ch) or (ch == "\\" and pos + 1 < n and text[pos + 1] != "\n"):
            end = _consume_css_ident(text, pos)
            if end < n and text[end] == "(" and _unescape_css(text[pos:end]).lower() == "url":
                _, pos = _consume_css_url(text, end + 1)
            else:
                pos = end
        elif ch == "(":
            depth += 1
            pos += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
            pos += 1
        elif depth == 0 and ch == ";":
            return pos + 1
        elif depth == 0 and ch in {"{", "}"}:
            return pos
        else:
            pos += 1
    return n


def _sanitize_css(
    css_text: str,
    *,
    base_dir: str,
    inline_asset: Callable[[str, bool], str | None],
    escape_close_style: bool = False,
) -> str:
    """Single-pass CSS Syntax Level 3 sanitizer: strips comments & `@import`, rewrites `url(...)`, escapes `</style`."""
    text = css_text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    out: list[str] = []
    pos, n = 0, len(text)
    while pos < n:
        ch = text[pos]
        if text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            out.append(" ")
            pos = n if end == -1 else end + 2
        elif ch in {'"', "'"}:
            end, _ = _consume_css_string(text, pos)
            out.append(text[pos:end])
            pos = end
        elif ch == "@":
            end = _consume_css_ident(text, pos + 1)
            if end > pos + 1 and _unescape_css(text[pos + 1 : end]).lower() == "import":
                pos = _consume_css_import(text, end)
            else:
                out.append(text[pos:end])
                pos = end
        elif _is_css_ident_char(ch) or (ch == "\\" and pos + 1 < n and text[pos + 1] != "\n"):
            end = _consume_css_ident(text, pos)
            if end < n and text[end] == "(" and _unescape_css(text[pos:end]).lower() == "url":
                raw_arg, pos = _consume_css_url(text, end + 1)
                out.append(_rewrite_css_url(raw_arg, base_dir=base_dir, inline_asset=inline_asset))
            else:
                out.append(text[pos:end])
                pos = end
        else:
            out.append(ch)
            pos += 1
    result = "".join(out)
    return _CLOSE_STYLE_RE.sub(r"<\/style", result) if escape_close_style else result


def _decode_css(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _sanitize_srcset(value: str, *, base_dir: str, ctx: str) -> str | None:
    """Drop relative/unsafe `srcset` entries (checking ZipSlip first); keep safe http(s)/data images."""
    kept: list[str] = []
    pos, n = 0, len(value)
    while pos < n:
        while pos < n and value[pos] in " \t\r\n\f,":
            pos += 1
        if pos >= n:
            break
        start = pos
        while pos < n and value[pos] not in " \t\r\n\f":
            pos += 1
        url_tok, desc = value[start:pos], ""
        if url_tok.endswith(","):
            url_tok = url_tok.rstrip(",")
        else:
            comma_idx = value.find(",", pos)
            desc = (value[pos:] if comma_idx == -1 else value[pos:comma_idx]).strip()
            pos = n if comma_idx == -1 else comma_idx + 1
        cleaned = _CTRL_WS_RE.sub("", url_tok).strip()
        if not cleaned:
            continue
        parts = urlsplit(cleaned)
        scheme = parts.scheme.lower()
        if (scheme == "data" and _is_safe_data_uri(cleaned, allow_svg=True)) or scheme in _EXT_HTTP_SCHEMES:
            kept.append(f"{cleaned} {desc}".strip())
        elif not scheme and not parts.netloc:
            _resolve_href(base_dir, url_tok, ctx=ctx)
    return ", ".join(kept) if kept else None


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


def _iter_chapter_flow(root: ET.Element) -> Iterator[ET.Element]:
    for child in root:
        classes = set((child.attrib.get("class") or "").split())
        if child.tag == "aside" or classes & _KICKER_SKIP_CLASSES:
            continue
        yield child
        yield from _iter_chapter_flow(child)


def _normalize_chapter_kickers(section_el: ET.Element) -> None:
    """Convert decorative `<h4>`–`<h6>` kickers preceding chapter `<h2>` into `<p class="lg-chapter-kicker">`."""
    pending: list[ET.Element] = []
    found_h2 = False
    for el in _iter_chapter_flow(section_el):
        classes = set((el.attrib.get("class") or "").split())
        if el.tag == "h2":
            found_h2 = True
            break
        if el.tag == "p" and "lg-src" in classes:
            break
        if el.tag in {"h4", "h5", "h6"}:
            pending.append(el)
    if found_h2 and pending:
        for el in pending:
            el.tag = "p"
            existing = [
                c for c in (el.attrib.get("class") or "").split() if c != "lg-chapter-kicker"
            ]
            el.attrib["class"] = " ".join(["lg-chapter-kicker", *existing])


def _poem_group_class(elem: ET.Element) -> str | None:
    classes = set(elem.attrib.get("class", "").split())
    if elem.tag != "div" or not {"lg-unit", "lg-poem"} <= classes:
        return None
    return "lg-stanza-group" if "lg-poem-stanza" in classes else "lg-poem-group"


def _group_poem_units(parent: ET.Element) -> None:
    """Wrap contiguous runs of stanzas or legacy lines in their own poem groups."""
    children = list(parent)
    for child in children:
        _group_poem_units(child)
    if len(children) < 2:
        return
    new_children: list[ET.Element] = []
    run: list[ET.Element] = []
    run_class: str | None = None

    def _flush() -> None:
        if len(run) >= 2 and run_class is not None:
            group = ET.Element("div", {"class": run_class})
            group.tail = run[-1].tail
            run[-1].tail = None
            group.extend(run)
            new_children.append(group)
        else:
            new_children.extend(run)
        run.clear()

    for child in children:
        group_class = _poem_group_class(child)
        if group_class != run_class:
            _flush()
            run_class = group_class
        if group_class is not None:
            run.append(child)
            if (child.tail or "").strip():
                _flush()
        else:
            new_children.append(child)
    _flush()
    if len(new_children) != len(children):
        parent[:] = new_children


def _is_reference_section(zpath: str, section_el: ET.Element) -> bool:
    if "linguary" in zpath.lower().split("/")[:-1]:
        return True
    return any(
        _local(el.tag).lower() == "section" and "lg-sec" in el.attrib.get("class", "").split()
        for el in section_el.iter()
    )


def _rewrite_section(
    body: ET.Element,
    *,
    idx: int,
    zpath: str,
    doc_lang: str,
    sec_anchors: dict[str, str],
    id_maps: dict[str, dict[str, str]],
    inline_asset: Callable[[str, bool], str | None],
) -> tuple[ET.Element, bool, bool]:
    sec_dir = posixpath.dirname(zpath)
    own_ids = id_maps[zpath]
    has_translations = False

    def _walk(
        elem: ET.Element,
        *,
        is_root: bool = False,
        in_cover: bool = False,
        in_previously: bool = False,
    ) -> None:
        nonlocal has_translations
        tag = "section" if is_root else _local(elem.tag).lower()
        if not is_root:
            if tag == "h1":
                tag = "h2"
            if in_previously and tag == "h2":
                tag = "h3"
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
                if key_lower in _CANONICAL_URL_ATTRS or key_lower == "style":
                    attrs[key_lower] = val
                else:
                    attrs[key] = val

        if is_root:
            attrs["id"] = f"sec-{idx}"
            classes = [
                c for c in attrs.get("class", "").split()
                if c not in {"lg-html-section", "lg-html-ref-section"}
            ]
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
        child_in_previously = in_previously or (
            tag == "aside" and "linguary-previously" in elem_classes
        )

        if "style" in attrs:
            sanitized_style = _sanitize_css(
                attrs["style"], base_dir=sec_dir, inline_asset=inline_asset
            )
            if sanitized_style.strip():
                attrs["style"] = sanitized_style
            else:
                attrs.pop("style", None)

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
                    else:
                        attrs.pop("href", None)

        inline_attr_names = _INLINE_ASSET_ATTRS.get(tag, ())
        non_inline_names = list(_NON_INLINE_ASSET_ATTRS.get(tag, ()))
        if "background" in attrs:
            non_inline_names.append("background")

        for attr_name in (*inline_attr_names, *non_inline_names):
            is_inlineable = attr_name in inline_attr_names
            raw = (attrs.get(attr_name) or "").strip()
            if not raw:
                if not is_inlineable:
                    attrs.pop(attr_name, None)
                continue
            cleaned = _CTRL_WS_RE.sub("", raw).strip()
            parts = urlsplit(cleaned)
            scheme = parts.scheme.lower()
            allow_svg = is_inlineable and tag in _SVG_INLINE_TAGS
            if scheme == "data":
                allow_data = is_inlineable or tag == "object" or attr_name == "background"
                if not (allow_data and _is_safe_data_uri(cleaned, allow_svg=allow_svg)):
                    attrs.pop(attr_name, None)
                continue
            if scheme in _EXT_HTTP_SCHEMES:
                continue
            if scheme or parts.netloc:
                if is_inlineable:
                    raise ValueError(f"Unsafe asset URI in <{tag} {attr_name}>: {raw!r}")
                attrs.pop(attr_name, None)
                continue
            target, frag = _resolve_href(sec_dir, raw, ctx=f"<{tag} {attr_name}>")
            data_uri = inline_asset(target, allow_svg) if is_inlineable else None
            if data_uri is not None:
                attrs[attr_name] = f"{data_uri}#{quote(frag, safe='')}" if frag else data_uri
            else:
                attrs.pop(attr_name, None)

        handled_url_attrs = set(inline_attr_names) | set(non_inline_names)
        for url_attr in list(attrs):
            if url_attr not in _CANONICAL_URL_ATTRS or url_attr in handled_url_attrs:
                continue
            if url_attr == "href" and tag == "a":
                continue
            val = attrs[url_attr]
            if url_attr == "srcset":
                rewritten = _sanitize_srcset(val, base_dir=sec_dir, ctx=f"<{tag} srcset>")
                if rewritten is not None:
                    attrs[url_attr] = rewritten
                else:
                    attrs.pop(url_attr, None)
                continue
            cleaned = _CTRL_WS_RE.sub("", val).strip()
            scheme = urlsplit(cleaned).scheme.lower()
            if scheme == "data" and not _is_safe_data_uri(cleaned, allow_svg=False):
                attrs.pop(url_attr, None)
            elif (
                scheme
                and (url_attr in _STRICT_NAV_URL_ATTRS or url_attr == "href")
                and scheme not in _EXT_LINK_SCHEMES
            ):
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
            _walk(child, in_cover=child_in_cover, in_previously=child_in_previously)
            prev = child

    _walk(body, is_root=True)
    is_ref = _is_reference_section(zpath, body)
    if is_ref:
        body.attrib["class"] += " lg-html-ref-section"
        if (
            posixpath.basename(zpath).lower() == "legend.xhtml"
            or body.find(f".//*[@id='sec-{idx}--legend']") is not None
        ):
            body.set("data-lg-legend", "1")
        has_translations = False
    _normalize_chapter_kickers(body)
    _group_poem_units(body)
    return body, has_translations, is_ref


def _heading_translation(section: ET.Element, title: str) -> str:
    heading = next((el for el in _iter_chapter_flow(section) if el.tag == "h2"), None)
    if heading is None:
        return ""
    parents = {child: parent for parent in section.iter() for child in parent}
    siblings = list(parents[heading])
    idx = siblings.index(heading) + 1
    if idx == len(siblings) or "lg-heading-tr" not in siblings[idx].get("class", "").split():
        return ""
    translation = siblings[idx]
    text = _clean("".join(translation.itertext()))
    original = _clean("".join(heading.itertext()))
    if not text or text.casefold() in {title.casefold(), original.casefold()}:
        return ""
    while "lang" not in translation.attrib and translation in parents:
        translation = parents[translation]
    lang_attr = f' lang="{html.escape(lang)}"' if (lang := translation.get("lang")) else ""
    return f' <span{lang_attr}>{html.escape(text)}</span>'


def _toc_item_html(idx: int, title: str, link_lang: str, is_ref: bool, section: ET.Element) -> str:
    lang_attr = f' lang="{html.escape(link_lang, quote=True)}"' if link_lang else ""
    ref_attr = ' data-lg-ref-target="1"' if is_ref else ""
    translation = "" if is_ref else _heading_translation(section, title)
    return f'<li><a href="#sec-{idx}"{lang_attr}{ref_attr}>{html.escape(title)}{translation}</a></li>'


def export_epub_to_html(epub_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Export an EPUB archive to a single self-contained static HTML file (`index.html`)."""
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
        manifest_mime: dict[str, str] = {}
        nav_zpath: str | None = None
        manifest_el = next((el for el in opf_root if _local(el.tag) == "manifest"), None)
        if manifest_el is not None:
            for el in manifest_el:
                if _local(el.tag) == "item" and el.attrib.get("id") and el.attrib.get("href"):
                    zpath, _ = _resolve_href(opf_dir, el.attrib["href"], ctx="OPF manifest href")
                    mt = (el.attrib.get("media-type") or "").strip()
                    manifest[el.attrib["id"].strip()] = (zpath, mt)
                    manifest_mime[zpath] = mt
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

        data_uri_cache: dict[str, str] = {}
        embedded_assets: set[str] = set()

        def _inline_asset(target_zpath: str, allow_svg: bool) -> str | None:
            if target_zpath not in entries:
                return None
            norm_mt = _normalize_inline_mime(
                manifest_mime.get(target_zpath, ""),
                zpath=target_zpath,
                allow_svg=allow_svg,
            )
            if norm_mt is None:
                return None
            cached = data_uri_cache.get(target_zpath)
            if cached is None:
                b64 = base64.b64encode(zf.read(entries[target_zpath])).decode("ascii")
                cached = f"data:{norm_mt};base64,{b64}"
                data_uri_cache[target_zpath] = cached
            embedded_assets.add(target_zpath)
            return cached

        inlined_css_blocks: list[str] = []
        for css_zp in css_paths:
            css_text = _sanitize_css(
                _decode_css(zf.read(entries[css_zp])),
                base_dir=posixpath.dirname(css_zp),
                inline_asset=_inline_asset,
                escape_close_style=True,
            )
            embedded_assets.add(css_zp)
            inlined_css_blocks.append(f"  <style>\n{css_text}\n  </style>\n")

        rendered: list[str] = []
        toc_items: list[str] = []
        has_translations = False
        for idx, zp, title, doc_lang, body in parsed:
            sec_el, sec_has_tr, is_ref = _rewrite_section(
                body,
                idx=idx,
                zpath=zp,
                doc_lang=doc_lang,
                sec_anchors=sec_anchors,
                id_maps=id_maps,
                inline_asset=_inline_asset,
            )
            has_translations = has_translations or sec_has_tr
            toc_items.append(_toc_item_html(idx, title, doc_lang or book_lang, is_ref, sec_el))
            rendered.append(ET.tostring(sec_el, encoding="unicode", method="html"))

    css_block = "".join(inlined_css_blocks)
    nav_tags = "\n".join(f"      {item}" for item in toc_items)
    topbar_nav_tags = "\n".join(f"        {item}" for item in toc_items)
    sections_html = "\n".join(rendered)
    escaped_title = html.escape(book_title)
    escaped_lang = html.escape(book_lang, quote=True)
    tr_toggle_html = (
        '    <template class="lg-html-tr-toggle-template">'
        '<button type="button" class="lg-html-tr-toggle" lang="ru" aria-pressed="false" hidden>'
        "Скрыть переводы</button></template>\n"
        if has_translations
        else ""
    )
    js_body = _NAV_JS
    if has_translations:
        storage_key = _build_storage_key(book_identifier, book_title, book_lang, epub_file.name)
        js_body += _TR_TOGGLE_JS.replace("__STORAGE_KEY__", json.dumps(storage_key))
    viewer_js = f"(() => {{\n{js_body}}})();\n"
    script_html = f"  <script>\n{viewer_js}  </script>\n"
    index_path = _safe_out_path(output_root, "index.html")
    index_html = (
        f'<!DOCTYPE html>\n<html lang="{escaped_lang}">\n<head>\n'
        '  <meta charset="utf-8">\n  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{escaped_title}</title>\n{css_block}  <style>\n{_WRAPPER_CSS}  </style>\n"
        '</head>\n<body id="top">\n'
        '  <header class="lg-html-topbar" lang="ru">\n'
        '    <details class="lg-html-toc-menu">\n'
        '      <summary lang="ru">Содержание</summary>\n'
        f"      <ol>\n{topbar_nav_tags}\n      </ol>\n"
        "    </details>\n"
        f'    <span class="lg-html-topbar-title" lang="{escaped_lang}">{escaped_title}</span>\n'
        '    <template class="lg-html-return-btn-template">'
        '<button type="button" class="lg-html-return-btn" lang="ru" hidden>← Вернуться</button></template>\n'
        f"{tr_toggle_html}"
        '    <a class="lg-html-top-link" href="#top" lang="ru" aria-label="Наверх">↑</a>\n'
        "  </header>\n"
        '  <nav class="lg-html-nav" lang="ru" aria-label="Содержание">\n'
        f'    <h1 lang="{escaped_lang}">{escaped_title}</h1>\n    <ol>\n{nav_tags}\n    </ol>\n  </nav>\n'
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
        "assets_count": len(embedded_assets),
        "stylesheets": list(css_paths),
    }


__all__ = ["export_epub_to_html"]
