"""EPUB export: target book assembly and built-in technical checks (PRD § 20).

Implementation of port `linguary.application.ports.epub.EpubWriter`. Assembly is symmetric to import:
one `DocumentSection` corresponds to one reading-order XHTML document, retaining the source
document path so that internal links remain valid without address rewriting.

A chapter is assembled in reading order: `Previously in Chapter ...` from the previous chapter summary,
`Before You Read`, then each block as reading units. When a layout is present those items share one
`section.lg-front` with the chapter's who-is-who and review, and empty items are left out. Units come
from `request.layout`. A missing layout, or a block absent from it, is one source span with no
translation and no notes. The writer does not build the layout. Legend, IPA key, and book who-is-who
are documents only when those tuples are non-empty. The LLM does not participate in assembly.

A `PRESERVE_OPAQUE` block is transferred using source markup from the EPUB book — otherwise anything
the importer did not descend into would be lost: whole tables and images inside them. An opaque copy
is made only for a leaf block: for a footnote block with nested paragraphs, an opaque copy would
duplicate both text and identifiers.

The order of guarantees is as follows: assembly itself normalizes the book into a valid state
(an unresolvable internal link unwraps into text, duplicate `id` is stripped, an `<img>` without a file
is removed — each case with a warning), and `verify_exported_epub` independently validates
the already-written file. A built-in check failure is an `EpubExportFatalError`, ensuring no partially-assembled
artifact remains on disk.
"""

from __future__ import annotations

import os
import posixpath
import re
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from urllib.parse import unquote

from lxml import etree  # ty: ignore[missing-module-member]

from linguary.adapters.epub.images import read_image_dimensions, write_zip_entry
from linguary.adapters.epub.inline import clean_dc_text, local_name
from linguary.adapters.epub.resources import package_path
from linguary.application.analysis_merge import sanitize_before_you_read_explanation
from linguary.application.layout.book import BookLayout
from linguary.application.layout.legend import legend_lines
from linguary.application.layout.units import _normalize_english_apostrophes
from linguary.application.ports.epub import (
    EpubExportFatalError,
    EpubImportFatalError,
    EpubWriteRequest,
    EpubWriter,
    ExportedBook,
    ExportWarning,
    ExportWarningKind,
)
from linguary.application.verse import detect_verse_stanza_runs
from linguary.domain import (
    BlockType,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    InlineAnnotation,
    InlineAnnotationType,
    SupportStatus,
)
from linguary.domain.document import SectionRole, is_front_matter

_XHTML_NAMESPACE = "http://www.w3.org/1999/xhtml"
_EPUB_NAMESPACE = "http://www.idpf.org/2007/ops"
_OPF_NAMESPACE = "http://www.idpf.org/2007/opf"
_DC_NAMESPACE = "http://purl.org/dc/elements/1.1/"
_CONTAINER_NAMESPACE = "urn:oasis:names:tc:opendocument:xmlns:container"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

#: Package directory inside archive: documents and resources reside relative to it.
_PACKAGE_DIRECTORY = "OEBPS"
_PACKAGE_FILE = "content.opf"
_NAVIGATION_FILE = "nav.xhtml"
_STYLESHEET_FILE = "linguary.css"
_MIMETYPE = "application/epub+zip"

#: Source book table of contents in EPUB2 format. The target book is assembled as EPUB3 with
#: its own nav, whereas legacy NCX describes the no-longer-existing structure.
_NCX_MEDIA_TYPE = "application/x-dtbncx+xml"

#: Support statuses under which a resource is included in the target book.
_EXPORTED_STATUSES = frozenset({SupportStatus.SUPPORTED, SupportStatus.PRESERVE_OPAQUE})

#: Consecutive blocks are grouped under a shared parent: importer splits lists
#: and blockquotes into individual elements, and without a wrapper the book would produce a single-item list
#: per item.
_GROUPING_TAGS: Mapping[BlockType, str] = {
    BlockType.LIST_ITEM: "ul",
    BlockType.QUOTE: "blockquote",
}

#: Elements where block text is not written inside: their content is the element itself.
_VOID_TAGS = frozenset({"img", "hr", "br"})

#: Styling tags by inline markup type.
_ANNOTATION_TAGS: Mapping[InlineAnnotationType, str] = {
    InlineAnnotationType.ITALIC: "i",
    InlineAnnotationType.BOLD: "b",
    InlineAnnotationType.EMPHASIS: "em",
    InlineAnnotationType.LINK: "a",
    InlineAnnotationType.FOOTNOTE_REFERENCE: "a",
}

#: Reading-unit styling. The left line stays on the translation. Parts have no boxes,
#: no background, and no generated text. Type stays at least 0.85em except the marker.
_STYLESHEET = """/* Linguary: оформление учебных слоёв поверх оригинала книги. */
img {
  max-width: 100%;
  height: auto;
}

.linguary-before-you-read {
  margin: 1.5em 0;
  padding: 0.2em 0 0.2em 0.9em;
  border-left: 0.2em solid;
  font-size: 1em;
  color: inherit;
}

.linguary-previously {
  margin: 0.8em 0 1.4em;
  padding: 0.5em 0;
  border-top: 0.06em solid;
  border-bottom: 0.06em solid;
  border-left: none;
  font-size: 0.86em;
  color: inherit;
}

.linguary-previously .linguary-summary-translation {
  margin-top: 0.25em;
  padding-left: 0.9em;
  font-style: italic;
  color: inherit;
}

.lg-speech-guide {
  margin: 0.8em 0 1.2em;
  padding: 0.45em 0;
  border-top: 0.06em solid;
  border-bottom: 0.06em solid;
  color: inherit;
}

.lg-unit {
  margin: 0 0 0.7em;
  page-break-inside: avoid;
  break-inside: avoid;
  color: inherit;
}

.lg-unit.lg-unit-long {
  page-break-inside: auto;
  break-inside: auto;
}

.lg-cover {
  margin: 0;
  padding: 0;
  text-align: center;
}

.lg-cover img {
  max-width: 100%;
  max-height: 100%;
}

.lg-cover svg {
  max-width: 100%;
  max-height: 100%;
}

.lg-unit.lg-end {
  margin-bottom: 1.4em;
}

.lg-unit.lg-end.lg-unit-compact {
  margin-bottom: 0.3em;
}

.lg-poem {
  margin-left: 1.2em;
}

.lg-unit.lg-end.lg-poem {
  margin-bottom: 0.45em;
}

blockquote {
  margin: 0.8em 0;
  padding: 0;
}

.lg-quote {
  margin-left: 1.2em;
  margin-right: 1.2em;
}

.lg-quote > .lg-src {
  text-indent: 0;
}

.lg-src {
  -webkit-hyphens: auto;
  -epub-hyphens: auto;
  hyphens: auto;
}

.lg-cont > .lg-src {
  text-indent: 0;
}

.lg-tr {
  margin: 0.55em 0 0 1.3em;
  padding-left: 0.7em;
  border-left: 0.12em solid;
  font-size: 0.88em;
  color: inherit;
  -webkit-hyphens: auto;
  -epub-hyphens: auto;
  hyphens: auto;
  page-break-before: avoid;
  break-before: avoid;
}

.lg-tr.lg-heading-tr {
  margin: 0.25em 0 0;
  padding-left: 0;
  border-left: none;
  font-style: italic;
  font-size: 0.92em;
}

.lg-notes,
.lg-notes-aux {
  list-style: none;
  margin: 0.25em 0 0 1em;
  padding-left: 1.7em;
  font-size: 0.85em;
  color: inherit;
  -webkit-hyphens: auto;
  -epub-hyphens: auto;
  hyphens: auto;
  page-break-before: avoid;
  break-before: avoid;
}

.lg-note-part {
  display: inline;
}

.lg-notes > li {
  text-indent: -1em;
}

.lg-notes-aux > li {
  text-indent: 0;
}

.lg-notes-aux > li.lg-ipa-group {
  margin-top: 0.25em;
}

.center {
  text-align: center;
  text-indent: 0;
}

.center .lg-tr,
.center .lg-notes {
  text-align: left;
}

.center .lg-notes-aux {
  text-align: left;
}

.lg-frontmatter-centered {
  text-align: center;
}

.lg-frontmatter-centered .lg-src {
  text-indent: 0;
}

.pagebreak {
  page-break-before: always;
  break-before: page;
}

p.pagebreak {
  margin: 0;
  padding: 0;
  line-height: 0;
}

a.lg-ref,
a.lg-ref:link,
a.lg-ref:visited {
  text-decoration: none;
  color: inherit;
  -webkit-text-fill-color: currentColor;
}

a.lg-ref + a.lg-ref {
  margin-left: 0.18em;
}

a.lg-ref sup,
.lg-num {
  font-size: 0.7em;
  font-style: normal;
  font-weight: normal;
  vertical-align: super;
  line-height: 0;
}

sup.lg-ref-sep {
  font-size: 0.7em;
  font-style: normal;
  font-weight: normal;
  vertical-align: super;
  line-height: 0;
  margin: 0 0.05em;
}

.lg-example-ref sup {
  font-size: 0.7em;
  font-style: normal;
  font-weight: normal;
  vertical-align: super;
  line-height: 0;
}

.lg-term {
  font-weight: bold;
}

.lg-ipa {
  font-family: "Charis SIL", "Doulos SIL", "Gentium Plus", "DejaVu Sans", "Liberation Sans", "Noto Sans", "Segoe UI", "Arial Unicode MS", sans-serif;
  hyphens: none;
  -webkit-hyphens: none;
  -epub-hyphens: none;
}

.lg-ipa-item {
  white-space: normal;
}

.lg-ipa-form {
  font-style: italic;
}

.lg-kind {
  font-style: italic;
}

h1,
h2,
h3,
h4,
.lg-num {
  hyphens: none;
  -webkit-hyphens: none;
  -epub-hyphens: none;
}

p {
  orphans: 2;
  widows: 2;
}

.linguary-anchors {
  display: none;
}

.lg-front,
.lg-sec {
  margin: 0.4em 0 1.6em;
  font-size: 0.9em;
  color: inherit;
  -webkit-hyphens: auto;
  -epub-hyphens: auto;
  hyphens: auto;
}

.lg-front h2,
.lg-front h3,
.lg-front h4,
.lg-sec h1,
.lg-sec h2,
.lg-sec h3 {
  margin: 0.8em 0 0.2em;
  font-size: 1em;
  page-break-after: avoid;
  break-after: avoid;
  color: inherit;
}

.lg-front p,
.lg-sec p {
  margin: 0.25em 0;
  text-indent: 0;
  color: inherit;
}

.lg-entries {
  list-style: none;
  margin: 0.3em 0;
  padding-left: 1.2em;
  color: inherit;
}

.lg-entries > li {
  margin: 0.25em 0;
  text-indent: -1.2em;
  page-break-inside: avoid;
  break-inside: avoid;
}

.lg-head {
  font-weight: bold;
}

.lg-src-ref {
  font-style: italic;
}

.lg-key {
  width: 100%;
  margin: 0.4em 0;
  font-size: 0.95em;
  border-collapse: collapse;
  color: inherit;
}

.lg-key th,
.lg-key td {
  padding: 0.2em 0.6em 0.2em 0;
  text-align: left;
  vertical-align: top;
  border-bottom: 0.04em solid;
  color: inherit;
}

.lg-key tr.lg-key-group th {
  padding-top: 0.7em;
  font-weight: bold;
}

.lg-url {
  word-break: break-all;
  overflow-wrap: anywhere;
  font-family: monospace;
  font-size: 0.9em;
}

.lg-license {
  margin-top: 0.8em;
  font-size: 0.92em;
}

.lg-newpage {
  page-break-before: always;
  break-before: page;
}
"""


class EpubExportWriter(EpubWriter):
    """Assembles target EPUB from canonical model, resources, and processing results."""

    def write(self, request: EpubWriteRequest) -> ExportedBook:
        """Assembles the book and validates the exported file; verification failure is `FATAL`.

        The book is assembled next to the target path and replaces it only after
        passing built-in verification checks: an unsuccessful assembly must not destroy
        a previous successful export of the same book.
        """
        warnings = _ExportWarnings()
        exported_sections = _exported_sections(request)
        potential_resources = {
            _contained_name(resource.source_path)
            for resource in request.document.resources
            if resource.support_status in _EXPORTED_STATUSES
            and resource.media_type != _NCX_MEDIA_TYPE
        }
        used = set(potential_resources) | {
            _contained_name(section.source_resource_path)
            for section in exported_sections
        }
        used.update((_NAVIGATION_FILE, _STYLESHEET_FILE, _PACKAGE_FILE))
        pages = _book_page_hrefs(request.layout, used)
        with _OpaqueSource(request.source_epub_path) as opaque:
            chapters = _render_chapters(request, opaque=opaque, warnings=warnings)
        chapters = _insert_book_pages(chapters, request, pages)
        nav_root = _navigation(chapters, document=request.document)
        referenced_paths = (
            _collect_referenced_resource_paths(chapters, nav_root=nav_root, request=request)
            if request.layout is not None
            else None
        )
        payloads = dict(_resource_payloads(request, warnings, referenced_paths=referenced_paths))
        media_types = {
            href: media_type
            for href, media_type in _resource_media_types(request).items()
            if href in payloads
        }
        known_files = (
            set(payloads)
            | {chapter.href for chapter in chapters}
            | {_NAVIGATION_FILE, _STYLESHEET_FILE}
        )
        _resolve_references(
            chapters, known_files=known_files, warnings=warnings, payloads=payloads
        )
        source_dc = (
            (None, None)
            if clean_dc_text(request.document.metadata.rights)
            and clean_dc_text(request.document.metadata.description)
            else _read_source_dc_metadata(request.source_epub_path)
        )
        _append_book_payloads(
            payloads,
            document=request.document,
            chapters=chapters,
            media_types=media_types,
            nav_root=nav_root,
            source_dc=source_dc,
        )
        target = Path(request.target_path)
        draft = target.with_name(f"{target.name}.part")
        try:
            _write_archive(draft, payloads=payloads)
            failures = verify_exported_epub(
                draft, expected_spine=tuple(chapter.href for chapter in chapters)
            )
            if failures:
                raise EpubExportFatalError(
                    "собранный EPUB не прошёл встроенные технические проверки: "
                    + "; ".join(f"{failure.kind}: {failure.message}" for failure in failures)
                )
            draft.replace(target)
        finally:
            draft.unlink(missing_ok=True)
        return ExportedBook(path=str(target), warnings=warnings.collected())


@dataclass(slots=True)
class _Chapter:
    """Ready chapter document: path inside book, title, and XHTML tree."""

    section_id: str
    href: str
    title: str
    root: etree._Element
    linear: bool = True
    language: str | None = None


@dataclass(frozen=True, slots=True)
class _BookPageHrefs:
    """Generated apparatus paths. None means that tuple was empty."""

    legend: str | None = None
    ipa: str | None = None
    who: str | None = None


def _book_page_hrefs(layout: BookLayout | None, used: set[str]) -> _BookPageHrefs:
    """Reserve a file only for a non-empty legend, IPA key, or book who-is-who."""
    if layout is None:
        return _BookPageHrefs()
    return _BookPageHrefs(
        legend=_unique_resource_name("linguary/legend.xhtml", used) if layout.legend else None,
        ipa=_unique_resource_name("linguary/ipa-key.xhtml", used) if layout.ipa_key else None,
        who=_unique_resource_name("linguary/who-is-who.xhtml", used) if layout.who_is_who else None,
    )


_CHAPTER_SECTION_CLASSES: Mapping[str, str] = {
    "previously": "linguary-previously",
    "before_you_read": "linguary-before-you-read",
    "review": "lg-review",
    "speech_guide": "lg-speech-guide",
}


def _rendered_chapter_sections(chapters: Sequence[_Chapter]) -> frozenset[str]:
    """Return chapter-front section keys actually present in rendered chapter XHTML."""
    class_to_key = {css_class: key for key, css_class in _CHAPTER_SECTION_CLASSES.items()}
    found: set[str] = set()
    for chapter in chapters:
        for element in chapter.root.iter():
            raw_class = element.get("class")
            if not raw_class:
                continue
            for token in raw_class.split():
                key = class_to_key.get(token)
                if key is not None:
                    found.add(key)
                    if len(found) == len(class_to_key):
                        return frozenset(found)
    return frozenset(found)


def _effective_legend_lines(
    chapters: Sequence[_Chapter],
    layout: BookLayout,
) -> tuple[str, ...]:
    """Recompute legend lines without chapter-front sections absent from rendered chapters."""
    tracked = layout.features.sections & frozenset(_CHAPTER_SECTION_CLASSES)
    if not tracked:
        return layout.legend
    missing = tracked - _rendered_chapter_sections(chapters)
    if not missing:
        return layout.legend
    return legend_lines(replace(layout.features, sections=layout.features.sections - missing))


def _insert_book_pages(
    chapters: Sequence[_Chapter],
    request: EpubWriteRequest,
    pages: _BookPageHrefs,
) -> tuple[_Chapter, ...]:
    """Front matter, then legend and IPA key, then the book, then who-is-who."""
    layout = request.layout
    if layout is None or (pages.legend is None and pages.ipa is None and pages.who is None):
        return tuple(chapters)
    from linguary.adapters.epub.book_pages import (
        IPA_KEY_TITLE,
        LEGEND_TITLE,
        WHO_IS_WHO_TITLE,
        ipa_key_document,
        legend_document,
        who_is_who_document,
    )

    leading, rest = _split_leading_front_matter(chapters, request)
    target = request.document.target_language
    source = request.document.source_language
    front: list[_Chapter] = []
    effective_legend = _effective_legend_lines(chapters, layout) if pages.legend is not None else ()
    if pages.legend is not None and effective_legend:
        front.append(
            _Chapter(
                "linguary-legend",
                pages.legend,
                LEGEND_TITLE,
                legend_document(
                    effective_legend,
                    language=target,
                    stylesheet=_relative_href(pages.legend, _STYLESHEET_FILE),
                    source_language=source,
                    include_example=bool(
                        (layout.features.has_translation or layout.features.has_notes)
                        and source == "en"
                    ),
                    english_help=layout.features.english_help,
                    has_translation=layout.features.has_translation,
                    has_standalone_ipa=layout.features.has_standalone_ipa,
                    has_speakers=layout.features.has_speakers,
                    ipa_variants=layout.features.ipa_variants,
                ),
                language=target,
            )
        )
    if pages.ipa is not None:
        front.append(
            _Chapter(
                "linguary-ipa-key",
                pages.ipa,
                IPA_KEY_TITLE,
                ipa_key_document(
                    layout.ipa_key,
                    language=target,
                    example_language=source,
                    stylesheet=_relative_href(pages.ipa, _STYLESHEET_FILE),
                    ipa_variants=layout.features.ipa_variants,
                ),
                language=target,
            )
        )
    who: tuple[_Chapter, ...] = ()
    if pages.who is not None:
        who = (
            _Chapter(
                "linguary-who-is-who",
                pages.who,
                WHO_IS_WHO_TITLE,
                who_is_who_document(
                    layout.who_is_who,
                    language=target,
                    source_language=source,
                    stylesheet=_relative_href(pages.who, _STYLESHEET_FILE),
                ),
                language=target,
            ),
        )
    return tuple(leading) + tuple(front) + tuple(rest) + who


_DROPPED_TOC_FILENAMES = frozenset(
    {
        "contents",
        "toc",
        "nav",
        "table_of_contents",
        "tableofcontents",
    }
)

_DROPPED_TOC_TITLES = frozenset(
    {
        "contents",
        "table of contents",
        "toc",
        "оглавление",
        "содержание",
    }
)

_DROPPED_PROMO_FILENAMES = frozenset(
    {
        "advert",
        "advertisement",
        "adcard",
        "also_by",
        "alsoby",
        "about_the_publisher",
        "publisher_promo",
        "promo",
    }
)

_PROTECTED_FRONT_MATTER_STEMS = frozenset(
    {
        "title",
        "titlepage",
        "title_page",
        "halftitle",
        "half_title",
        "dedication",
        "copyright",
        "colophon",
        "imprint",
        "epigraph",
    }
)

_DROPPED_PROMO_RE = re.compile(
    r"\b(?:also\s+by|about\s+the\s+publisher|other\s+books\s+by|advert(?:isement|ising)?)\b",
    re.IGNORECASE,
)

_BARE_DOMAIN_TITLE_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?[\w-]+\.(?:com|org|net|co\.uk)/?$",
    re.IGNORECASE,
)

_PROMO_HEADING_RE = re.compile(
    r"\b(?:sign\s+up|newsletter|online\s+(?:experience|shop|store)|official\s+(?:shop|store))\b",
    re.IGNORECASE,
)

_PROMO_DOMAIN_CTA_RE = re.compile(
    r"\b(?:visit|discover|sign\s+up|newsletter|online\s+(?:experience|shop|store)|official\s+(?:shop|store))\b",
    re.IGNORECASE,
)

_DOMAIN_IN_TEXT_RE = re.compile(
    r"\b[\w-]+\.(?:com|org|net|co\.uk)\b",
    re.IGNORECASE,
)

_COPYRIGHT_MARKERS = frozenset(
    {"copyright", "©", "isbn", "all rights reserved", "все права защищены"}
)


def _is_dropped_front_matter(
    section: DocumentSection, document: CanonicalDocument
) -> bool:
    """Whether a non-story section is a promo, preview excerpt, or duplicate front HTML TOC to omit.

    Covers, part dividers, back matter, and editorial front matter (title,
    dedication, copyright) are preserved as source-only sections.
    """
    role = document.section_role(section)
    if role in (SectionRole.PROMO_INSERT, SectionRole.PREVIEW_EXCERPT):
        return True
    if role is SectionRole.BACK_MATTER:
        return False
    if not document.is_non_story_section(section):
        return False
    if document.is_cover_section(section) or document.is_part_divider(section):
        return False

    filename = section.source_resource_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = filename.rsplit(".", 1)[0].casefold()
    if stem in _DROPPED_TOC_FILENAMES or stem in _DROPPED_PROMO_FILENAMES:
        return True
    stem_tokens = set(re.split(r"[-_\s]+", stem))
    if stem_tokens & {"toc", "contents", "advert", "advertisement", "promo"}:
        return True

    title_norm = " ".join(section.title.split()).casefold().strip("\"'«»")
    headings = tuple(
        " ".join(block.text.split()).casefold().strip("\"'«»")
        for block in section.blocks
        if block.type is BlockType.HEADING and block.text.strip()
    )
    if title_norm in _DROPPED_TOC_TITLES or any(
        heading in _DROPPED_TOC_TITLES for heading in headings
    ):
        return True

    text_blocks = tuple(
        " ".join(block.text.split())
        for block in section.blocks
        if block.type
        in (BlockType.PARAGRAPH, BlockType.POEM, BlockType.QUOTE, BlockType.LIST_ITEM)
        and block.text.strip()
    )
    all_text_lower = " ".join((title_norm, *headings, *(b.casefold() for b in text_blocks)))
    is_protected_editorial = (
        stem in _PROTECTED_FRONT_MATTER_STEMS
        or bool(stem_tokens & _PROTECTED_FRONT_MATTER_STEMS)
        or any(marker in all_text_lower for marker in _COPYRIGHT_MARKERS)
    )

    if _DROPPED_PROMO_RE.search(title_norm) or any(
        _DROPPED_PROMO_RE.search(heading) for heading in headings
    ):
        return True

    if not is_protected_editorial:
        if _BARE_DOMAIN_TITLE_RE.match(title_norm) or (
            len(headings) == 1 and _BARE_DOMAIN_TITLE_RE.match(headings[0])
        ):
            return True
        if _PROMO_HEADING_RE.search(title_norm) or any(
            _PROMO_HEADING_RE.search(heading) for heading in headings
        ):
            return True
        if (
            (_PROMO_DOMAIN_CTA_RE.search(title_norm) and _DOMAIN_IN_TEXT_RE.search(title_norm))
            or any(
                _PROMO_DOMAIN_CTA_RE.search(heading) and _DOMAIN_IN_TEXT_RE.search(heading)
                for heading in headings
            )
        ):
            return True

    if text_blocks and not is_protected_editorial:
        sample = " ".join(text_blocks[:3])
        if _DROPPED_PROMO_RE.search(sample):
            return True
        if _PROMO_DOMAIN_CTA_RE.search(sample) and _DOMAIN_IN_TEXT_RE.search(sample):
            return True
    return False


def _exported_sections(request: EpubWriteRequest) -> tuple[DocumentSection, ...]:
    """Sections written into a book.

    Without a layout, every section is exported. A learner layout keeps the
    cover, standalone part dividers, and editorial front matter (title,
    dedication, copyright) as source-only sections, and drops redundant HTML
    tables of contents and publisher promotional inserts.
    """
    sections = request.document.ordered_sections
    if request.layout is None:
        return sections
    return tuple(
        section
        for section in sections
        if not _is_dropped_front_matter(section, request.document)
    )


def _split_leading_front_matter(
    chapters: Sequence[_Chapter], request: EpubWriteRequest
) -> tuple[list[_Chapter], list[_Chapter]]:
    """Opening front matter stays ahead of the legend. Part dividers and later sections keep their order."""
    document = request.document
    exported = {section.id for section in _exported_sections(request)}
    leading: list[_Chapter] = []
    rest: list[_Chapter] = []
    started = False
    for chapter in chapters:
        if chapter.section_id not in exported:
            continue
        section = document.section(chapter.section_id)
        if (
            not started
            and document.is_front_matter(section)
            and not document.is_part_divider(section)
        ):
            leading.append(chapter)
            continue
        started = True
        rest.append(chapter)
    return leading, rest


@dataclass(slots=True)
class _Occurrences:
    """Occurrences of a single divergence kind in a single chapter: example and count."""

    example: str
    count: int = 1


@dataclass(slots=True)
class _ExportWarnings:
    """Export warnings aggregated by kind and chapter.

    A separate line for every dropped page break would turn the warning list into noise:
    Gutenberg editions contain hundreds of such constructs. Occurrences are therefore
    accumulated, and the user receives one warning per kind and chapter — with an example
    and the count of affected occurrences.
    """

    _occurrences: dict[tuple[ExportWarningKind, str | None], _Occurrences] = field(
        default_factory=dict
    )

    def record(
        self, kind: ExportWarningKind, *, section_id: str | None, detail: str
    ) -> None:
        """Records a single instance of divergence between the exported and source book."""
        occurrences = self._occurrences.get((kind, section_id))
        if occurrences is None:
            self._occurrences[(kind, section_id)] = _Occurrences(example=detail)
            return
        occurrences.count += 1

    def collected(self) -> tuple[ExportWarning, ...]:
        """Export warnings from accumulated occurrences."""
        return tuple(
            ExportWarning(
                kind=kind,
                message=(
                    occurrences.example
                    if occurrences.count == 1
                    else f"{occurrences.example}. Всего таких случаев: {occurrences.count}"
                ),
                section_id=section_id,
            )
            for (kind, section_id), occurrences in self._occurrences.items()
        )


_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_REF_ATTRIBUTES = ("src", "href", _XLINK_HREF, "data", "poster")
_CSS_URL_RE = re.compile(r"""url\(\s*(['"]?)([^)'"]+)\1\s*\)""", re.IGNORECASE)
_CSS_IMPORT_RE = re.compile(
    r"""@import\s+(?:url\(\s*)?['"]([^'"]+)['"]\s*\)?""", re.IGNORECASE
)


def _add_resolved_ref(target_set: set[str], raw_ref: str, *, base: str) -> None:
    stripped = raw_ref.strip()
    if not stripped or stripped.startswith("#") or _is_external(stripped):
        return
    resolved, _ = _resolve_target(stripped, base=base)
    for candidate in (resolved, unquote(resolved)):
        normalized = posixpath.normpath(candidate.replace("\\", "/"))
        if normalized and not normalized.startswith(("/", "..")):
            target_set.add(normalized)


def _collect_referenced_resource_paths(
    chapters: Sequence[_Chapter],
    *,
    nav_root: etree._Element,
    request: EpubWriteRequest,
) -> set[str]:
    """Collect local resource paths actually referenced by exported XHTML documents and CSS."""
    referenced: set[str] = set()
    docs: list[tuple[str, etree._Element]] = [(chapter.href, chapter.root) for chapter in chapters]
    docs.append((_NAVIGATION_FILE, nav_root))
    for doc_href, root in docs:
        for element in root.iter():
            for attr in _REF_ATTRIBUTES:
                value = element.get(attr)
                if value:
                    _add_resolved_ref(referenced, value, base=doc_href)
    css_resources = {
        _contained_name(resource.source_path): resource
        for resource in request.document.resources
        if resource.support_status in _EXPORTED_STATUSES
        and resource.media_type.split(";", 1)[0].strip().lower() == "text/css"
    }
    visited_css: set[str] = set()
    pending_css = [
        href for href in css_resources if href in referenced or unquote(href) in referenced
    ]
    while pending_css:
        css_href = pending_css.pop()
        if css_href in visited_css:
            continue
        visited_css.add(css_href)
        resource = css_resources[css_href]
        stored = request.stored_resource_paths.get(resource.source_path)
        if stored is None:
            continue
        css_path = Path(stored)
        if not css_path.is_file():
            continue
        css_text = css_path.read_text(encoding="utf-8", errors="ignore")
        before = len(referenced)
        for match in _CSS_URL_RE.finditer(css_text):
            _add_resolved_ref(referenced, match.group(2), base=css_href)
        for match in _CSS_IMPORT_RE.finditer(css_text):
            _add_resolved_ref(referenced, match.group(1), base=css_href)
        if len(referenced) > before:
            for href in css_resources:
                if (
                    (href in referenced or unquote(href) in referenced)
                    and href not in visited_css
                ):
                    pending_css.append(href)
    return referenced


def _read_source_dc_metadata(source_epub_path: str | None) -> tuple[str | None, str | None]:
    """Read `dc:rights` and `dc:description` from the source EPUB OPF as a zero-migration fallback."""
    if not source_epub_path:
        return None, None
    path = Path(source_epub_path)
    if not path.is_file():
        return None, None
    try:
        parser = etree.XMLParser(
            resolve_entities=False, load_dtd=False, no_network=True, recover=False
        )
        with zipfile.ZipFile(path) as archive:
            opf_path = package_path(archive)
            opf_root = etree.fromstring(archive.read(opf_path), parser=parser)
    except (OSError, KeyError, zipfile.BadZipFile, etree.XMLSyntaxError, EpubImportFatalError):
        return None, None
    rights = None
    description = None
    for elem in opf_root.findall(f".//{{{_DC_NAMESPACE}}}rights"):
        text = clean_dc_text("".join(elem.itertext()))
        if text:
            rights = text
            break
    for elem in opf_root.findall(f".//{{{_DC_NAMESPACE}}}description"):
        text = clean_dc_text("".join(elem.itertext()))
        if text:
            description = text
            break
    return rights, description


def _resource_payloads(
    request: EpubWriteRequest,
    warnings: _ExportWarnings,
    *,
    referenced_paths: set[str] | None = None,
) -> Iterable[tuple[str, bytes]]:
    """Book resource contents for the new archive.

    A resource without a stored copy does not break the book: this is expected for a book imported
    without a resource store — it is assembled without images, and the user receives a warning.
    A declared copy missing from disk is a different matter: the store is corrupted,
    and assembling a book with a missing required resource is forbidden.
    """
    exported = {item.id for item in _exported_sections(request)}
    skipped_sections = {
        _contained_name(section.source_resource_path)
        for section in request.document.ordered_sections
        if section.id not in exported
    }
    for resource in request.document.resources:
        if resource.support_status not in _EXPORTED_STATUSES:
            continue
        if resource.media_type == _NCX_MEDIA_TYPE:
            continue
        contained = _contained_name(resource.source_path)
        if contained in skipped_sections:
            continue
        if referenced_paths is not None and contained not in referenced_paths and unquote(contained) not in referenced_paths:
            continue
        stored = request.stored_resource_paths.get(resource.source_path)
        if stored is None:
            warnings.record(
                ExportWarningKind.MISSING_RESOURCE,
                section_id=None,
                detail=(
                    f"ресурс {resource.source_path} не сохранён в хранилище книги "
                    f"и в итоговую книгу не перенесён"
                ),
            )
            continue
        path = Path(stored)
        if not path.is_file():
            raise EpubExportFatalError(
                f"копия ресурса {resource.source_path} книги {request.document.id} "
                f"отсутствует в хранилище: {stored}"
            )
        yield contained, path.read_bytes()


def _resource_media_types(request: EpubWriteRequest) -> Mapping[str, str]:
    """Book resource media types as declared in the source book manifest."""
    return {
        _contained_name(resource.source_path): resource.media_type
        for resource in request.document.resources
    }


_FRONT_MATTER_FILENAMES = frozenset(
    {
        "cover",
        "title",
        "titlepage",
        "title_page",
        "halftitle",
        "half_title",
        "copyright",
        "colophon",
        "imprint",
        "contents",
        "toc",
        "nav",
    }
)

_FRONT_MATTER_TITLES = frozenset(
    {
        "cover",
        "contents",
        "table of contents",
        "toc",
        "оглавление",
        "содержание",
        "title",
        "title page",
        "titlepage",
        "half title",
        "half-title",
        "титул",
        "титульный лист",
        "copyright",
        "colophon",
    }
)


_is_front_matter = is_front_matter


def _render_chapters(
    request: EpubWriteRequest,
    *,
    opaque: _OpaqueSource,
    warnings: _ExportWarnings,
) -> tuple[_Chapter, ...]:
    """Chapter documents in reading order.

    Introductory front matter sections (title page, table of contents) and notes pages have no recap,
    and a story chapter following them recaps the last preceding story chapter.
    Story chapter numbering is not displaced by front matter sections.
    """
    renderer = _ChapterRenderer(request=request, opaque=opaque, warnings=warnings)
    chapters: list[_Chapter] = []
    previous: DocumentSection | None = None
    story_chapter_number = 1
    for section in _exported_sections(request):
        role = request.document.section_role(section)
        is_non_story = request.document.is_non_story_section(section)
        is_back = role is SectionRole.BACK_MATTER
        is_front = request.document.is_front_matter(section)
        number = 0 if is_non_story else story_chapter_number
        if section.is_notes_only:
            epub_type: str | None = None
            source_only = False
        elif is_back:
            epub_type = "backmatter"
            source_only = True
        elif is_non_story:
            epub_type = "frontmatter"
            source_only = not request.document.has_meaningful_part_title(section)
        else:
            epub_type = "chapter"
            source_only = False
        chapters.append(
            renderer.render(
                section,
                number=number,
                previous=None if is_non_story else previous,
                is_front_matter=is_front,
                epub_type=epub_type,
                source_only=source_only,
            )
        )
        if not section.is_notes_only and not is_non_story:
            previous = section
            story_chapter_number += 1
    return tuple(chapters)


_CENTERED_FRONT_MATTER_STEMS = frozenset(
    {
        "title",
        "titlepage",
        "title_page",
        "halftitle",
        "half_title",
        "dedication",
        "epigraph",
    }
)

_CENTERED_FRONT_MATTER_TITLES = frozenset(
    {
        "title",
        "title page",
        "titlepage",
        "half title",
        "half-title",
        "титул",
        "титульный лист",
        "dedication",
        "посвящение",
        "epigraph",
        "эпиграф",
    }
)

_COPYRIGHT_STEMS = frozenset({"copyright", "colophon", "imprint"})
_ADDRESS_TITLE_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|No)\.$")
_DIALOGUE_QUOTE_CHARS = frozenset({'"', "“", "”", "‘", "«", "»"})


def _is_centered_front_matter(
    section: DocumentSection, document: CanonicalDocument
) -> bool:
    """Whether a front-matter section is a title/dedication/epigraph page to center (not copyright)."""
    if document.section_role(section) is not SectionRole.FRONT_MATTER:
        return False
    filename = section.source_resource_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = filename.rsplit(".", 1)[0].casefold()
    stem_tokens = set(re.split(r"[-_\s]+", stem))
    if stem in _COPYRIGHT_STEMS or (stem_tokens & _COPYRIGHT_STEMS):
        return False
    title_norm = " ".join(section.title.split()).casefold().strip("\"'«»")
    all_text_lower = " ".join(
        (title_norm, *(block.text.casefold() for block in section.blocks if block.text))
    )
    if any(marker in all_text_lower for marker in _COPYRIGHT_MARKERS):
        return False
    return bool(
        stem in _CENTERED_FRONT_MATTER_STEMS
        or (stem_tokens & _CENTERED_FRONT_MATTER_STEMS)
        or title_norm in _CENTERED_FRONT_MATTER_TITLES
    )


def _split_leading_headings(
    roots: Sequence[DocumentBlock],
) -> tuple[tuple[DocumentBlock, ...], tuple[DocumentBlock, ...]]:
    """Extract leading heading/vignette prefix before chapter front matter; trim trailing images."""
    last_heading = -1
    for index, block in enumerate(roots):
        if block.type is BlockType.HEADING:
            last_heading = index
        elif block.type is BlockType.IMAGE and not block.text.strip():
            continue
        elif (
            block.type is BlockType.OTHER
            and block.support_status is not SupportStatus.PRESERVE_OPAQUE
            and not block.text.strip()
        ):
            continue
        else:
            break
    if last_heading < 0:
        return (), tuple(roots)
    split_at = last_heading + 1
    return tuple(roots[:split_at]), tuple(roots[split_at:])


def _is_short_address_line(block: DocumentBlock) -> bool:
    """Whether a block looks like a short address/signature/list line eligible for compact spacing."""
    if block.type not in (BlockType.PARAGRAPH, BlockType.QUOTE):
        return False
    text = " ".join(block.text.split())
    if not text or len(text) > 55:
        return False
    if any(ch in _DIALOGUE_QUOTE_CHARS for ch in text):
        return False
    if text[-1] in ".!?…":
        return bool(_ADDRESS_TITLE_ABBREV_RE.search(text))
    return True


def _compact_block_ids(
    blocks: Sequence[DocumentBlock], *, is_centered_frontmatter: bool = False
) -> set[str]:
    """Blocks that should receive ``lg-unit-compact`` for tighter vertical rhythm."""
    compact: set[str] = set()
    total = len(blocks)
    for index, block in enumerate(blocks):
        if is_centered_frontmatter and index < total - 1:
            compact.add(block.id)
        if (
            block.type is BlockType.HEADING
            and index + 1 < total
            and blocks[index + 1].type is BlockType.HEADING
        ):
            compact.add(block.id)
        if (
            block.type is BlockType.LIST_ITEM
            and index + 1 < total
            and blocks[index + 1].type is BlockType.LIST_ITEM
        ):
            compact.add(block.id)

    run_start: int | None = None
    for index, block in enumerate(blocks):
        if _is_short_address_line(block):
            if run_start is None:
                run_start = index
        else:
            if run_start is not None and index - run_start >= 2:
                for run_idx in range(run_start, index - 1):
                    compact.add(blocks[run_idx].id)
            run_start = None
    if run_start is not None and total - run_start >= 2:
        for run_idx in range(run_start, total - 1):
            compact.add(blocks[run_idx].id)
    return compact


class _ChapterRenderer:
    """Renders a single chapter XHTML document."""

    def __init__(
        self,
        *,
        request: EpubWriteRequest,
        opaque: _OpaqueSource,
        warnings: _ExportWarnings,
    ) -> None:
        self._request = request
        self._opaque = opaque
        self._warnings = warnings
        self._document = request.document

    @property
    def _show_ipa_variant(self) -> bool:
        layout = self._request.layout
        return layout.features.show_ipa_variant if layout is not None else True

    def render(
        self,
        section: DocumentSection,
        *,
        number: int,
        previous: DocumentSection | None,
        is_front_matter: bool = False,
        epub_type: str | None = None,
        source_only: bool | None = None,
    ) -> _Chapter:
        """Assembles the whole chapter: learning sections, blocks, and aid layers.

        A notes page is assembled without chapter markup or learning sections before
        the text: its footnotes are translated, but it is not a chapter itself.
        Introductory front matter and trailing back matter sections are assembled
        without learning materials, footnotes, or translations (except meaningful
        part dividers, which keep `epub:type="frontmatter"` with `source_only=False`).
        """
        href = _contained_name(section.source_resource_path)
        root = _xhtml_document(
            title=section.title,
            language=self._document.source_language,
            stylesheet=_relative_href(href, _STYLESHEET_FILE),
        )
        body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
        resolved_epub_type = epub_type
        if resolved_epub_type is None and not section.is_notes_only:
            resolved_epub_type = "frontmatter" if is_front_matter else "chapter"
        resolved_source_only = (
            (is_front_matter and not self._document.has_meaningful_part_title(section))
            if source_only is None
            else source_only
        )
        if section.is_notes_only:
            self._append_blocks(
                body, section, href=href, number=number, source_only=False
            )
        elif resolved_epub_type in ("frontmatter", "backmatter"):
            is_centered = resolved_epub_type == "frontmatter" and _is_centered_front_matter(
                section, self._document
            )
            section_attrs = {f"{{{_EPUB_NAMESPACE}}}type": resolved_epub_type}
            if is_centered:
                section_attrs["class"] = "lg-frontmatter-centered"
            container = _sub(body, "section", section_attrs)
            self._append_blocks(
                container,
                section,
                href=href,
                number=number,
                source_only=resolved_source_only,
                is_centered_frontmatter=is_centered,
            )
        else:
            container = _sub(body, "section", {f"{{{_EPUB_NAMESPACE}}}type": "chapter"})
            roots, children, state = self._prepare_section_blocks(
                container, section, href=href, number=number
            )
            leading_headings, body_roots = _split_leading_headings(roots)
            if leading_headings:
                self._append_siblings(
                    container,
                    leading_headings,
                    children=children,
                    state=state,
                    source_only=False,
                )
            self._append_chapter_front(container, section, previous)
            if body_roots:
                self._append_siblings(
                    container,
                    body_roots,
                    children=children,
                    state=state,
                    source_only=False,
                )
        return _Chapter(
            section_id=section.id, href=href, title=section.title, root=root
        )

    def _append_chapter_front(
        self,
        container: etree._Element,
        section: DocumentSection,
        previous: DocumentSection | None,
    ) -> None:
        """One `section.lg-front` when a layout is present. Empty items are omitted.

        Without a layout the historical Previously and Before You Read sections
        stay direct children of the chapter. Front matter and notes pages do
        not call this.
        """
        if self._request.layout is None:
            self._append_previously(container, previous)
            self._append_before_you_read(container, section)
            return
        from linguary.adapters.epub.book_pages import append_review, append_speech_guides

        front = _element("section", {"class": "lg-front"})
        self._append_previously(front, previous)
        chapter = self._request.layout.chapters.get(section.id)
        show_review = (
            self._request.layout is None
            or "review" in self._request.layout.features.sections
        )
        if chapter is not None and show_review:
            append_review(front, chapter.review, source_language=self._document.source_language)
        if chapter is not None and chapter.speech_guides:
            append_speech_guides(
                front,
                chapter.speech_guides,
                source_language=self._document.source_language,
                language=self._document.target_language,
            )
        if "before_you_read" in self._request.layout.features.sections:
            self._append_before_you_read(front, section)
        if len(front):
            container.append(front)

    def _append_previously(
        self, container: etree._Element, previous: DocumentSection | None
    ) -> None:
        """`Previously in Chapter ...` aside from previous chapter summary (PRD § 19.2)."""
        if previous is None:
            return
        material = self._request.learning_materials.get(previous.id)
        summary = material.chapter_summary.strip() if material else ""
        if not summary:
            return
        block = _sub(container, "aside", {"class": "linguary-previously"})
        _sub(block, "h2").text = _previously_heading(previous.title)
        normalize_en_apostrophes = self._document.source_language.strip().lower() == "en"
        for index, paragraph in enumerate(_paragraphs(summary)):
            is_ru_translation = index % 2 == 1 and _is_russian_paragraph(paragraph)
            attributes = (
                {"class": "linguary-summary-translation", "lang": "ru", _XML_LANG: "ru"}
                if is_ru_translation
                else None
            )
            text = (
                _normalize_previously_apostrophes(paragraph)
                if normalize_en_apostrophes and not is_ru_translation
                else paragraph
            )
            _append_text(_sub(block, "p", attributes), text)

    def _append_before_you_read(
        self, container: etree._Element, section: DocumentSection
    ) -> None:
        """`Before You Read` section from this chapter's analysis (PRD § 19.1)."""
        material = self._request.learning_materials.get(section.id)
        if material is None or not material.before_you_read:
            return
        block = _sub(container, "section", {"class": "linguary-before-you-read"})
        _sub(block, "h2").text = "Before You Read"
        definitions = _sub(block, "dl")
        for entry in material.before_you_read:
            _sub(definitions, "dt").text = entry.expression
            _sub(definitions, "dd").text = (
                entry.explanation
                if section.id in self._request.verified_body_sections
                else sanitize_before_you_read_explanation(entry.explanation)
            )

    def _prepare_section_blocks(
        self,
        container: etree._Element,
        section: DocumentSection,
        *,
        href: str,
        number: int,
    ) -> tuple[
        tuple[DocumentBlock, ...], dict[str, list[DocumentBlock]], _SectionState
    ]:
        """Build root/child index, strip leading empty pagebreak, and reserve opaque ids once."""
        blocks = section.ordered_blocks
        children: dict[str, list[DocumentBlock]] = {}
        for block in blocks:
            if block.parent_id is not None:
                children.setdefault(block.parent_id, []).append(block)
        state = _SectionState(section=section, href=href, number=number)
        roots = tuple(block for block in blocks if block.parent_id is None)
        blocks_for_reserve = blocks
        if not section.is_notes_only and roots:
            leading_ids = self._extract_leading_empty_pagebreak_ids(
                roots[0], has_children=bool(children.get(roots[0].id))
            )
            if leading_ids is not None:
                dropped_id = roots[0].id
                blocks_for_reserve = tuple(
                    block for block in blocks if block.id != dropped_id
                )
                roots = roots[1:]
                self._attach_section_anchors(container, leading_ids, state=state)
        self._reserve_opaque_ids(blocks_for_reserve, state)
        return roots, children, state

    def _append_blocks(
        self,
        container: etree._Element,
        section: DocumentSection,
        *,
        href: str,
        number: int,
        source_only: bool = False,
        is_centered_frontmatter: bool = False,
    ) -> None:
        """Chapter blocks in source order, each one rendered as reading units."""
        roots, children, state = self._prepare_section_blocks(
            container, section, href=href, number=number
        )
        self._append_siblings(
            container,
            roots,
            children=children,
            state=state,
            source_only=source_only,
            is_centered_frontmatter=is_centered_frontmatter,
        )

    def _extract_leading_empty_pagebreak_ids(
        self, block: DocumentBlock, *, has_children: bool
    ) -> tuple[str, ...] | None:
        """Return anchor IDs if ``block`` is a leading empty pagebreak to drop, else ``None``."""
        if has_children:
            return None
        if block.text.replace("\xa0", "").strip():
            return None
        copied = (
            self._opaque.element(block)
            if block.support_status is SupportStatus.PRESERVE_OPAQUE
            else None
        )
        if block.type is BlockType.PAGE_BREAK:
            if copied is not None and not _is_empty_non_media_element(copied):
                return None
        elif (
            block.support_status is SupportStatus.PRESERVE_OPAQUE
            and copied is not None
            and _is_empty_opaque_pagebreak(copied)
        ):
            pass
        else:
            return None

        ids: list[str] = [anchor for anchor in _anchors(block) if anchor]
        if block.source_reference.element_id:
            ids.append(block.source_reference.element_id)
        if copied is not None:
            for node in copied.iter():
                node_id = node.get("id")
                if node_id:
                    ids.append(node_id)
        return tuple(dict.fromkeys(ids))

    def _attach_section_anchors(
        self,
        container: etree._Element,
        ids: Sequence[str],
        *,
        state: _SectionState,
    ) -> None:
        """Place the first transferred id on ``container`` and the rest in a hidden anchor block."""
        pending = [
            identifier
            for identifier in ids
            if identifier and identifier not in state.used_ids
        ]
        if not pending:
            return
        if container.get("id") is None:
            container.set("id", pending[0])
            state.used_ids.add(pending[0])
            pending = pending[1:]
        if pending:
            host = _element("div", {"class": "linguary-anchors"})
            for identifier in pending:
                _sub(host, "span", {"id": identifier})
                state.used_ids.add(identifier)
            container.insert(0, host)

    def _reserve_opaque_ids(
        self, blocks: Sequence[DocumentBlock], state: _SectionState
    ) -> None:
        """Ids already present in copied markup stay out of generated note ids.

        A shell with children is not copied. Its identifiers are written with
        the shell, so reserving them here would drop the targets.
        """
        parents = {block.parent_id for block in blocks if block.parent_id is not None}
        for block in blocks:
            if block.support_status is not SupportStatus.PRESERVE_OPAQUE:
                continue
            if block.id in parents:
                continue
            copied = self._opaque.element(block)
            if copied is None:
                continue
            for node in copied.iter():
                identifier = node.get("id")
                if identifier:
                    state.used_ids.add(identifier)

    def _verse_stanza_map(
        self,
        blocks: Sequence[DocumentBlock],
        *,
        children: Mapping[str, list[DocumentBlock]],
        state: _SectionState,
        parent_type: BlockType | None,
        source_only: bool,
    ) -> dict[str, tuple[DocumentBlock, ...]]:
        """Map the leading block id of each renderable verse stanza run to its blocks."""
        if len(blocks) < 2:
            return {}
        stanza_starts: dict[str, tuple[DocumentBlock, ...]] = {}
        segment: list[DocumentBlock] = []
        segment_wrapper: str | None = None

        def flush_segment() -> None:
            if len(segment) < 2:
                return
            for run in detect_verse_stanza_runs(segment):
                if len(run) < 2:
                    continue
                if all(
                    len(self._units_for(item, state=state, source_only=source_only)) == 1
                    for item in run
                ):
                    stanza_starts[run[0].id] = run

        for block in blocks:
            nested = children.get(block.id)
            wrapper = (
                None
                if block.type is BlockType.QUOTE and parent_type is BlockType.QUOTE
                else _GROUPING_TAGS.get(block.type)
            )
            eligible = (
                block.support_status is not SupportStatus.PRESERVE_OPAQUE
                and not nested
                and _renders_units(block, nested=False)
                and block.type not in {BlockType.LIST_ITEM, BlockType.FOOTNOTE}
                and wrapper is None
            )
            if not eligible or (segment and wrapper != segment_wrapper):
                flush_segment()
                segment = []
                segment_wrapper = None
                if not eligible:
                    continue
            if not segment:
                segment_wrapper = wrapper
            segment.append(block)
        flush_segment()
        return stanza_starts

    def _append_siblings(
        self,
        parent: etree._Element,
        blocks: Sequence[DocumentBlock],
        *,
        children: Mapping[str, list[DocumentBlock]],
        state: _SectionState,
        parent_type: BlockType | None = None,
        source_only: bool = False,
        is_centered_frontmatter: bool = False,
    ) -> None:
        """Sibling blocks. Consecutive list items and quotes share one wrapper."""
        from linguary.adapters.epub.layout_render import render_verse_stanza

        stanza_starts = self._verse_stanza_map(
            blocks,
            children=children,
            state=state,
            parent_type=parent_type,
            source_only=source_only,
        )
        compact_ids = _compact_block_ids(
            blocks, is_centered_frontmatter=is_centered_frontmatter
        )
        group: etree._Element | None = None
        grouped: BlockType | None = None
        index = 0
        while index < len(blocks):
            block = blocks[index]
            stanza_run = stanza_starts.get(block.id)
            if stanza_run is not None:
                group, grouped = None, None
                pairs = tuple(
                    (
                        item,
                        self._units_for(item, state=state, source_only=source_only)[0],
                    )
                    for item in stanza_run
                )
                render_verse_stanza(
                    parent,
                    pairs,
                    state=state,
                    source_language=self._document.source_language,
                    target_language=self._document.target_language,
                    show_ipa_variant=self._show_ipa_variant,
                )
                index += len(stanza_run)
                continue
            wrapper = (
                None
                if block.type is BlockType.QUOTE and parent_type is BlockType.QUOTE
                else _GROUPING_TAGS.get(block.type)
            )
            if wrapper is None or block.type is not grouped:
                group, grouped = None, None
            if wrapper is not None and group is None:
                group, grouped = _sub(parent, wrapper), block.type
            host = group if group is not None else parent
            self._append_block(
                host,
                block,
                children=children,
                state=state,
                parent_type=parent_type,
                source_only=source_only,
                compact=block.id in compact_ids,
            )
            index += 1

    def _append_block(
        self,
        parent: etree._Element,
        block: DocumentBlock,
        *,
        children: Mapping[str, list[DocumentBlock]],
        state: _SectionState,
        parent_type: BlockType | None,
        source_only: bool = False,
        compact: bool = False,
    ) -> None:
        """One block: opaque markup, or a shell plus reading units and nested blocks."""
        nested = tuple(children.get(block.id, ()))
        if block.support_status is SupportStatus.PRESERVE_OPAQUE and not nested:
            if self._append_opaque(parent, block, state):
                return
        host = parent
        if block.type is BlockType.LIST_ITEM:
            host = _sub(parent, "li")
        elif (
            block.type is BlockType.FOOTNOTE
            and parent_type is not BlockType.FOOTNOTE
        ):
            # The paragraph inside a footnote is the same block type. One aside.
            host = _sub(
                parent, "aside", {f"{{{_EPUB_NAMESPACE}}}type": "footnote"}
            )
            self._attach_anchors(parent, host, block, state=state, inside=True)
        if _renders_units(block, nested=bool(nested)):
            self._render_units(
                host, block, state=state, source_only=source_only, compact=compact
            )
        if nested:
            self._append_siblings(
                host,
                nested,
                children=children,
                state=state,
                parent_type=block.type,
                source_only=source_only,
            )

    def _append_opaque(
        self,
        parent: etree._Element,
        block: DocumentBlock,
        state: _SectionState,
    ) -> bool:
        """Copy source markup for a leaf the importer did not descend into.

        Returns false when the copy is missing and the text still has to be written.
        """
        copied = self._opaque.element(block)
        if copied is not None:
            if self._document.is_cover_section(state.section):
                wrapper = _sub(parent, "div", {"class": "lg-cover"})
                wrapper.append(copied)
                self._attach_anchors(wrapper, copied, block, state=state, inside=False)
                return True
            parent.append(copied)
            self._attach_anchors(parent, copied, block, state=state, inside=False)
            return True
        if not block.text and not _anchors(block):
            return True
        self._warnings.record(
            ExportWarningKind.OPAQUE_FRAGMENT_LOST,
            section_id=state.section.id,
            detail=(
                f"исходная разметка конструкции "
                f"{block.source_reference.structural_path} документа "
                f"{block.source_reference.resource_path} недоступна, "
                f"перенесён только её текст"
            ),
        )
        return False

    def _render_units(
        self,
        host: etree._Element,
        block: DocumentBlock,
        *,
        state: _SectionState,
        source_only: bool,
        compact: bool = False,
    ) -> None:
        """Units from the request layout. Source-only sections and missing entries stay source-only."""
        from linguary.adapters.epub.layout_render import render_cover_image, render_unit

        if (
            self._document.is_cover_section(state.section)
            and block.type is BlockType.IMAGE
            and not block.text.strip()
        ):
            render_cover_image(host, block, state=state)
            return

        show_ipa_variant = self._show_ipa_variant
        for unit in self._units_for(block, state=state, source_only=source_only):
            render_unit(
                host,
                block,
                unit,
                state=state,
                source_language=self._document.source_language,
                target_language=self._document.target_language,
                show_ipa_variant=show_ipa_variant,
                compact=compact,
            )

    def _units_for(
        self,
        block: DocumentBlock,
        *,
        state: _SectionState,
        source_only: bool,
    ):
        from linguary.adapters.epub.layout_render import source_only_unit

        if source_only:
            return (source_only_unit(block),)
        layout = self._request.layout
        chapter = None if layout is None else layout.chapters.get(state.section.id)
        units = None if chapter is None else chapter.units.get(block.id)
        if not units:
            return (source_only_unit(block),)
        return units

    def _attach_anchors(
        self,
        parent: etree._Element,
        element: etree._Element,
        block: DocumentBlock,
        *,
        state: _SectionState,
        inside: bool,
    ) -> None:
        """Block anchors: how the book text references this block.

        The first anchor becomes the element's id attribute; remaining anchors become empty
        `span` elements: losing them would make internal book references unresolvable.
        """
        pending = [
            anchor
            for anchor in _anchors(block)
            if anchor not in state.used_ids and not _contains_id(element, anchor)
        ]
        if inside and pending and element.get("id") is None:
            element.set("id", pending[0])
            state.used_ids.add(pending[0])
            pending = pending[1:]
        if not pending:
            return
        host = element
        if not inside or local_name(element) in _VOID_TAGS:
            host = _element("div", {"class": "linguary-anchors"})
            parent.insert(parent.index(element), host)
        for index, anchor in enumerate(pending):
            host.insert(index, _element("span", {"id": anchor}))
            state.used_ids.add(anchor)

@dataclass(slots=True)
class _SectionState:
    """Assembly state of a single chapter: allocated identifiers and note counter."""

    section: DocumentSection
    href: str
    number: int
    used_ids: set[str] = field(default_factory=set)
    notes: int = 0


class _OpaqueSource:
    """Source book as the markup provider for `PRESERVE_OPAQUE` blocks.

    An inaccessible or unparseable source file does not halt export: the block is transferred
    as text, and the user receives a warning. The book remains exportable even when
    the user has removed the source EPUB from the filesystem.
    """

    def __init__(self, source_path: str | None) -> None:
        self._archive: zipfile.ZipFile | None = None
        self._directory = ""
        self._documents: dict[str, etree._Element | None] = {}
        if not source_path or not Path(source_path).is_file():
            return
        try:
            archive = zipfile.ZipFile(source_path)
        except (OSError, zipfile.BadZipFile):
            return
        try:
            self._directory = posixpath.dirname(package_path(archive))
        except (
            OSError,
            KeyError,
            zipfile.BadZipFile,
            etree.XMLSyntaxError,
            EpubImportFatalError,
        ):
            archive.close()
            return
        self._archive = archive

    def __enter__(self) -> _OpaqueSource:
        return self

    def __exit__(self, *exception: object) -> None:
        if self._archive is not None:
            self._archive.close()
            self._archive = None

    def element(self, block: DocumentBlock) -> etree._Element | None:
        """Copy of the source block element, or `None` if unavailable."""
        root = self._document(block.source_reference.resource_path)
        if root is None:
            return None
        found = _element_at(root, block.source_reference.structural_path)
        if found is None:
            return None
        return _in_xhtml_namespace(deepcopy(found))

    def _document(self, resource_path: str) -> etree._Element | None:
        """Parsed source document of the book; parse results are cached."""
        if resource_path in self._documents:
            return self._documents[resource_path]
        root = self._parse(resource_path)
        self._documents[resource_path] = root
        return root

    def _parse(self, resource_path: str) -> etree._Element | None:
        if self._archive is None:
            return None
        name = posixpath.normpath(posixpath.join(self._directory, resource_path))
        try:
            content = self._archive.read(name)
        except (KeyError, OSError, zipfile.BadZipFile):
            return None
        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
        try:
            return etree.fromstring(content, parser=parser)
        except etree.XMLSyntaxError:
            return None


def _resolve_references(
    chapters: Sequence[_Chapter],
    *,
    known_files: set[str],
    warnings: _ExportWarnings,
    payloads: Mapping[str, bytes] | None = None,
) -> None:
    """Brings the book into a state where all internal references are resolvable.

    The source book may reference constructs that do not exist in the canonical model:
    an empty decoration dropped by import, or a document outside reading order. Leaving such
    a reference would produce a book that fails its own verification checks, so the reference
    is unwrapped into plain text, and the user receives a warning.
    """
    anchors = {chapter.href: _deduplicate_ids(chapter, warnings) for chapter in chapters}
    dimensions_cache: dict[str, tuple[int, int] | None] = {}
    for chapter in chapters:
        for element in tuple(chapter.root.iter()):
            tag = local_name(element)
            if tag == "a":
                _resolve_link(
                    element,
                    chapter=chapter,
                    known_files=known_files,
                    anchors=anchors,
                    warnings=warnings,
                )
            elif tag == "img":
                _resolve_image(
                    element,
                    chapter=chapter,
                    known_files=known_files,
                    warnings=warnings,
                    payloads=payloads,
                    dimensions_cache=dimensions_cache,
                )


def _deduplicate_ids(chapter: _Chapter, warnings: _ExportWarnings) -> set[str]:
    """Document identifiers; duplicate `id` is stripped from later elements."""
    seen: set[str] = set()
    for element in chapter.root.iter():
        identifier = element.get("id")
        if identifier is None:
            continue
        if identifier in seen:
            del element.attrib["id"]
            warnings.record(
                ExportWarningKind.UNRESOLVED_LINK,
                section_id=chapter.section_id,
                detail=(
                    f"идентификатор {identifier} встречается в документе {chapter.href} "
                    f"повторно; сохранено только первое вхождение"
                ),
            )
            continue
        seen.add(identifier)
    return seen


def _match_known_path(path: str, known: set[str] | frozenset[str]) -> str | None:
    if path in known:
        return path
    unquoted = unquote(path)
    if unquoted in known:
        return unquoted
    return None


def _resolve_link(
    element: etree._Element,
    *,
    chapter: _Chapter,
    known_files: set[str],
    anchors: Mapping[str, set[str]],
    warnings: _ExportWarnings,
) -> None:
    """Retains the link if it is resolvable, otherwise unwraps it into text."""
    href = element.get("href")
    if not href or _is_external(href):
        return
    path, fragment = _resolve_target(href, base=chapter.href)
    matched = _match_known_path(path, known_files)
    resolved = matched is not None and (
        not fragment or fragment in anchors.get(matched, frozenset())
    )
    if resolved:
        return
    _unwrap(element)
    warnings.record(
        ExportWarningKind.UNRESOLVED_LINK,
        section_id=chapter.section_id,
        detail=(
            f"внутренняя ссылка на {href} из документа {chapter.href} никуда не ведёт "
            f"в итоговой книге; текст ссылки сохранён"
        ),
    )


def _positive_int_attr(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if stripped.isdigit():
        parsed = int(stripped)
        return parsed if parsed > 0 else None
    return None


def _apply_image_dimensions(
    element: etree._Element,
    *,
    matched: str,
    payloads: Mapping[str, bytes],
    dimensions_cache: dict[str, tuple[int, int] | None] | None,
) -> None:
    existing_w = element.get("width")
    existing_h = element.get("height")
    if existing_w and existing_h:
        return
    if dimensions_cache is not None and matched in dimensions_cache:
        dims = dimensions_cache[matched]
    else:
        raw = payloads.get(matched)
        dims = read_image_dimensions(raw) if raw is not None else None
        if dimensions_cache is not None:
            dimensions_cache[matched] = dims
    if dims is None:
        return
    intrinsic_w, intrinsic_h = dims
    if not existing_w and not existing_h:
        element.set("width", str(intrinsic_w))
        element.set("height", str(intrinsic_h))
        return
    if existing_w and not existing_h:
        parsed_w = _positive_int_attr(existing_w)
        if parsed_w is not None:
            element.set("height", str(max(1, round(parsed_w * intrinsic_h / intrinsic_w))))
    elif existing_h and not existing_w:
        parsed_h = _positive_int_attr(existing_h)
        if parsed_h is not None:
            element.set("width", str(max(1, round(parsed_h * intrinsic_w / intrinsic_h))))


def _resolve_image(
    element: etree._Element,
    *,
    chapter: _Chapter,
    known_files: set[str],
    warnings: _ExportWarnings,
    payloads: Mapping[str, bytes] | None = None,
    dimensions_cache: dict[str, tuple[int, int] | None] | None = None,
) -> None:
    """Removes an image whose file is absent from the target book and populates `width`/`height`."""
    source = element.get("src")
    if source and _is_external(source):
        return
    if source:
        path, _ = _resolve_target(source, base=chapter.href)
        matched = _match_known_path(path, known_files)
        if matched is not None:
            if payloads is not None:
                _apply_image_dimensions(
                    element,
                    matched=matched,
                    payloads=payloads,
                    dimensions_cache=dimensions_cache,
                )
            return
    _unwrap(element)
    warnings.record(
        ExportWarningKind.MISSING_RESOURCE,
        section_id=chapter.section_id,
        detail=(
            f"изображение {source or 'без адреса файла'} из документа {chapter.href} "
            f"отсутствует в итоговой книге"
        ),
    )


def _append_book_payloads(
    payloads: dict[str, bytes],
    *,
    document: CanonicalDocument,
    chapters: Sequence[_Chapter],
    media_types: Mapping[str, str],
    nav_root: etree._Element | None = None,
    source_dc: tuple[str | None, str | None] = (None, None),
    metadata_records: Mapping[str, str] | None = None,
) -> None:
    """Appends chapter documents, navigation, stylesheet, and package file to book resources."""
    records = dict(metadata_records) if metadata_records else {}
    payloads.update(
        {chapter.href: _serialize(chapter.root) for chapter in chapters}
    )
    payloads[_STYLESHEET_FILE] = _STYLESHEET.encode("utf-8")
    payloads[_NAVIGATION_FILE] = _serialize(
        nav_root if nav_root is not None else _navigation(chapters, document=document)
    )
    payloads[_PACKAGE_FILE] = _serialize(
        _package(
            document=document,
            chapters=chapters,
            payloads=payloads,
            media_types=media_types,
            source_dc=source_dc,
            metadata_records=records,
        )
    )


def _navigation(
    chapters: Sequence[_Chapter], *, document: CanonicalDocument
) -> etree._Element:
    """EPUB3 navigation document: table of contents and valid spine-backed landmarks."""
    root = _xhtml_document(
        title=document.metadata.title,
        language=document.source_language,
        stylesheet=_STYLESHEET_FILE,
    )
    body = root.find(f"{{{_XHTML_NAMESPACE}}}body")
    navigation = _sub(
        body, "nav", {f"{{{_EPUB_NAMESPACE}}}type": "toc", "id": "toc"}
    )
    _sub(navigation, "h1").text = "Contents"
    listing = _sub(navigation, "ol")
    seen_entries: set[tuple[str, str]] = set()
    seen_titles: set[str] = set()
    sections_by_id = {section.id: section for section in document.sections}
    for chapter in chapters:
        href_norm = posixpath.normpath(chapter.href.replace("\\", "/"))
        title_norm = " ".join(chapter.title.split()).casefold()
        entry_key = (href_norm, title_norm)
        if entry_key in seen_entries:
            continue
        section = sections_by_id.get(chapter.section_id)
        if (
            title_norm
            and title_norm in seen_titles
            and section is not None
            and document.section_role(section)
            in (SectionRole.PREVIEW_EXCERPT, SectionRole.PROMO_INSERT)
        ):
            continue
        seen_entries.add(entry_key)
        if title_norm:
            seen_titles.add(title_norm)
        li_attrs: dict[str, str] | None = None
        if chapter.language and chapter.language != document.source_language:
            li_attrs = {"lang": chapter.language, _XML_LANG: chapter.language}
        link = _sub(_sub(listing, "li", li_attrs), "a", {"href": chapter.href})
        link.text = chapter.title

    landmarks: list[tuple[str, str, str, str | None]] = []
    cover_chapter = next(
        (
            ch
            for ch in chapters
            if (sec := sections_by_id.get(ch.section_id)) is not None
            and document.section_role(sec) is SectionRole.COVER
        ),
        None,
    )
    if cover_chapter is not None:
        landmarks.append(
            ("cover", cover_chapter.href, cover_chapter.title or "Cover", cover_chapter.language)
        )
    legend_chapter = next(
        (ch for ch in chapters if ch.section_id == "linguary-legend"),
        None,
    )
    if legend_chapter is not None:
        from linguary.adapters.epub.book_pages import LEGEND_TITLE

        landmarks.append(
            (
                "frontmatter",
                legend_chapter.href,
                legend_chapter.title or LEGEND_TITLE,
                legend_chapter.language,
            )
        )
    body_chapter = next(
        (
            ch
            for ch in chapters
            if (sec := sections_by_id.get(ch.section_id)) is not None
            and document.section_role(sec) is SectionRole.STORY_CHAPTER
        ),
        None,
    )
    if body_chapter is not None:
        landmarks.append(
            ("bodymatter", body_chapter.href, "Start of Content", None)
        )
    back_chapter = next(
        (ch for ch in chapters if ch.section_id == "linguary-who-is-who"),
        None,
    )
    if back_chapter is None:
        back_chapter = next(
            (
                ch
                for ch in chapters
                if (sec := sections_by_id.get(ch.section_id)) is not None
                and document.section_role(sec) is SectionRole.BACK_MATTER
            ),
            None,
        )
    if back_chapter is not None:
        landmarks.append(
            (
                "backmatter",
                back_chapter.href,
                back_chapter.title or "Back Matter",
                back_chapter.language,
            )
        )
    if landmarks:
        landmarks_nav = _sub(
            body,
            "nav",
            {f"{{{_EPUB_NAMESPACE}}}type": "landmarks", "id": "landmarks", "hidden": ""},
        )
        _sub(landmarks_nav, "h2").text = "Landmarks"
        landmarks_list = _sub(landmarks_nav, "ol")
        for landmark_type, href, label, lang in landmarks:
            lm_attrs = (
                {"lang": lang, _XML_LANG: lang}
                if lang and lang != document.source_language
                else None
            )
            li = _sub(landmarks_list, "li", lm_attrs)
            link = _sub(
                li, "a", {f"{{{_EPUB_NAMESPACE}}}type": landmark_type, "href": href}
            )
            link.text = label
    return root


def _package(
    *,
    document: CanonicalDocument,
    chapters: Sequence[_Chapter],
    payloads: Mapping[str, bytes],
    media_types: Mapping[str, str],
    source_dc: tuple[str | None, str | None] = (None, None),
    metadata_records: Mapping[str, str] | None = None,
) -> etree._Element:
    """OPF package file: book metadata, manifest, and reading order spine."""
    root = _element(
        f"{{{_OPF_NAMESPACE}}}package",
        {"version": "3.0", "unique-identifier": "pub-id"},
        nsmap={None: _OPF_NAMESPACE, "dc": _DC_NAMESPACE},
    )
    _append_metadata(
        _sub(root, f"{{{_OPF_NAMESPACE}}}metadata"),
        document,
        source_dc=source_dc,
        metadata_records=metadata_records,
    )
    manifest = _sub(root, f"{{{_OPF_NAMESPACE}}}manifest")
    manifest_payloads = (
        {href: data for href, data in payloads.items() if href not in metadata_records}
        if metadata_records
        else payloads
    )
    cover_image_href = _cover_image_href(
        chapters=chapters,
        document=document,
        payloads=manifest_payloads,
        media_types=media_types,
    )
    identifiers = _manifest_items(
        manifest,
        chapters=chapters,
        payloads=manifest_payloads,
        media_types=media_types,
        cover_image_href=cover_image_href,
    )
    spine = _sub(root, f"{{{_OPF_NAMESPACE}}}spine")
    for chapter in chapters:
        attrs = {"idref": identifiers[chapter.href]}
        if not chapter.linear:
            attrs["linear"] = "no"
        _sub(spine, f"{{{_OPF_NAMESPACE}}}itemref", attrs)
    return root


def _append_metadata(
    metadata: etree._Element,
    document: CanonicalDocument,
    *,
    source_dc: tuple[str | None, str | None] = (None, None),
    metadata_records: Mapping[str, str] | None = None,
) -> None:
    """Book metadata: retains metadata parsed by importer (PRD § 20)."""
    book_metadata = document.metadata
    identifier = _sub(metadata, f"{{{_DC_NAMESPACE}}}identifier", {"id": "pub-id"})
    identifier.text = book_metadata.identifier or f"urn:uuid:{document.id}"
    _sub(metadata, f"{{{_DC_NAMESPACE}}}title").text = book_metadata.title
    _sub(metadata, f"{{{_DC_NAMESPACE}}}language").text = document.source_language
    if document.target_language and document.target_language != document.source_language:
        _sub(metadata, f"{{{_DC_NAMESPACE}}}language").text = document.target_language
    for author in book_metadata.authors:
        _sub(metadata, f"{{{_DC_NAMESPACE}}}creator").text = author
    if book_metadata.publisher:
        _sub(metadata, f"{{{_DC_NAMESPACE}}}publisher").text = book_metadata.publisher
    rights = clean_dc_text(book_metadata.rights) or clean_dc_text(source_dc[0])
    if rights:
        _sub(metadata, f"{{{_DC_NAMESPACE}}}rights").text = rights
    description = clean_dc_text(book_metadata.description) or clean_dc_text(source_dc[1])
    if description:
        _sub(metadata, f"{{{_DC_NAMESPACE}}}description").text = description
    modified = _sub(
        metadata, f"{{{_OPF_NAMESPACE}}}meta", {"property": "dcterms:modified"}
    )
    modified.text = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for href, media_type in sorted((metadata_records or {}).items()):
        _sub(
            metadata,
            f"{{{_OPF_NAMESPACE}}}link",
            {"rel": "record", "href": href, "media-type": media_type},
        )


def _cover_image_href(
    *,
    chapters: Sequence[_Chapter],
    document: CanonicalDocument,
    payloads: Mapping[str, bytes],
    media_types: Mapping[str, str],
) -> str | None:
    """Manifest href of the first local image inside a cover section, or ``None``."""
    sections_by_id = {section.id: section for section in document.ordered_sections}
    payload_keys = set(payloads)
    for chapter in chapters:
        section = sections_by_id.get(chapter.section_id)
        if section is None or not document.is_cover_section(section):
            continue
        for element in chapter.root.iter():
            tag = local_name(element)
            if tag == "img":
                raw_ref = element.get("src")
            elif tag == "image":
                raw_ref = element.get(_XLINK_HREF) or element.get("href")
            else:
                continue
            if not raw_ref:
                continue
            cleaned_ref = raw_ref.strip()
            if not cleaned_ref or _is_external(cleaned_ref):
                continue
            resolved, _ = _resolve_target(cleaned_ref, base=chapter.href)
            matched = _match_known_path(resolved, payload_keys)
            if matched is None:
                continue
            media_type = (
                (media_types.get(matched) or _media_type(matched))
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if media_type.startswith("image/"):
                return matched
    return None


def _manifest_items(
    manifest: etree._Element,
    *,
    chapters: Sequence[_Chapter],
    payloads: Mapping[str, bytes],
    media_types: Mapping[str, str],
    cover_image_href: str | None = None,
) -> Mapping[str, str]:
    """Manifest items; returns the identifier for each book file."""
    identifiers: dict[str, str] = {}
    for number, href in enumerate(sorted(payloads), start=1):
        item_id = "nav" if href == _NAVIGATION_FILE else f"item-{number}"
        attributes = {
            "id": item_id,
            "href": href,
            "media-type": media_types.get(href) or _media_type(href),
        }
        if href == _NAVIGATION_FILE:
            attributes["properties"] = "nav"
        elif cover_image_href is not None and href == cover_image_href:
            attributes["properties"] = "cover-image"
        _sub(manifest, f"{{{_OPF_NAMESPACE}}}item", attributes)
        identifiers[href] = item_id
    return {chapter.href: identifiers[chapter.href] for chapter in chapters}


def _write_archive(target: Path, *, payloads: Mapping[str, bytes]) -> None:
    """Writes the book archive: uncompressed `mimetype` first, then container and contents."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            write_zip_entry(archive, "mimetype", _MIMETYPE)
            write_zip_entry(
                archive,
                "META-INF/container.xml",
                _serialize(_container(f"{_PACKAGE_DIRECTORY}/{_PACKAGE_FILE}")),
            )
            for href, payload in sorted(payloads.items()):
                write_zip_entry(archive, f"{_PACKAGE_DIRECTORY}/{href}", payload)
        os.chmod(target, 0o644)
    except OSError as error:
        target.unlink(missing_ok=True)
        raise EpubExportFatalError(
            f"итоговый EPUB {target} нельзя записать: {error}"
        ) from error


def _container(package_href: str) -> etree._Element:
    """`META-INF/container.xml`: location of package file in archive."""
    root = _element(
        f"{{{_CONTAINER_NAMESPACE}}}container",
        {"version": "1.0"},
        nsmap={None: _CONTAINER_NAMESPACE},
    )
    _sub(
        _sub(root, f"{{{_CONTAINER_NAMESPACE}}}rootfiles"),
        f"{{{_CONTAINER_NAMESPACE}}}rootfile",
        {
            "full-path": package_href,
            "media-type": "application/oebps-package+xml",
        },
    )
    return root


class ExportCheckKind(StrEnum):
    """Kind of verification failure during built-in technical check (PRD § 20)."""

    CONTAINER = "container"
    PACKAGE = "package"
    MANIFEST = "manifest"
    SPINE = "spine"
    NAVIGATION = "navigation"
    RESOURCE = "resource"
    LINK = "link"
    XHTML = "xhtml"
    CHAPTER_ORDER = "chapter_order"


@dataclass(frozen=True, slots=True)
class ExportCheckFailure:
    """A single failed verification check for an exported file."""

    kind: ExportCheckKind
    message: str


def verify_exported_epub(
    path: Path | str, *, expected_spine: Sequence[str] = ()
) -> tuple[ExportCheckFailure, ...]:
    """Built-in technical checks for an exported EPUB (PRD § 20).

    Validates an already-written file rather than intermediate assembly state: this ensures
    verification observes exactly what an e-reader would see, and allows testing against arbitrary
    or deliberately malformed files. No external tools required; verification is always performed.
    """
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as error:
        return (
            ExportCheckFailure(
                ExportCheckKind.CONTAINER, f"файл {path} не является архивом EPUB: {error}"
            ),
        )
    with archive:
        return _verify_archive(archive, expected_spine=tuple(expected_spine))


def _verify_archive(
    archive: zipfile.ZipFile, *, expected_spine: Sequence[str]
) -> tuple[ExportCheckFailure, ...]:
    """Verification checks on an opened book archive."""
    names = frozenset(archive.namelist())
    failures: list[ExportCheckFailure] = []
    if "mimetype" not in names:
        failures.append(
            ExportCheckFailure(ExportCheckKind.CONTAINER, "в архиве нет файла mimetype")
        )
    package_href = _package_href(archive, names, failures)
    if package_href is None:
        return tuple(failures)
    package = _parse(archive, package_href)
    if package is None:
        failures.append(
            ExportCheckFailure(
                ExportCheckKind.PACKAGE, f"файл пакета {package_href} нельзя разобрать"
            )
        )
        return tuple(failures)
    directory = posixpath.dirname(package_href)
    manifest = _manifest(package, directory=directory, failures=failures)
    spine = _spine(package, manifest=manifest, failures=failures)
    failures.extend(_missing_manifest_files(manifest, names=names))
    failures.extend(
        _missing_metadata_record_files(package, directory=directory, names=names)
    )
    documents = _parsed_documents(archive, manifest=manifest, failures=failures)
    failures.extend(
        _navigation_failures(manifest=manifest, documents=documents, spine=spine)
    )
    failures.extend(
        _reference_failures(documents=documents, names=names, manifest=manifest)
    )
    failures.extend(
        _order_failures(spine=spine, documents=documents, expected=expected_spine)
    )
    return tuple(failures)


def _package_href(
    archive: zipfile.ZipFile, names: frozenset[str], failures: list[ExportCheckFailure]
) -> str | None:
    """Package file path resolved via `META-INF/container.xml`."""
    if "META-INF/container.xml" not in names:
        failures.append(
            ExportCheckFailure(
                ExportCheckKind.CONTAINER, "в архиве нет META-INF/container.xml"
            )
        )
        return None
    container = _parse(archive, "META-INF/container.xml")
    if container is None:
        failures.append(
            ExportCheckFailure(
                ExportCheckKind.CONTAINER, "META-INF/container.xml нельзя разобрать"
            )
        )
        return None
    for element in container.iter():
        if local_name(element) == "rootfile" and element.get("full-path"):
            href = element.get("full-path", "")
            if href not in names:
                failures.append(
                    ExportCheckFailure(
                        ExportCheckKind.CONTAINER,
                        f"объявленный файл пакета {href} отсутствует в архиве",
                    )
                )
                return None
            return href
    failures.append(
        ExportCheckFailure(
            ExportCheckKind.CONTAINER, "в META-INF/container.xml не объявлен файл пакета"
        )
    )
    return None


@dataclass(frozen=True, slots=True)
class _ManifestItem:
    """Manifest item: path inside archive and content media type."""

    item_id: str
    name: str
    href: str
    media_type: str
    properties: str


def _manifest(
    package: etree._Element, *, directory: str, failures: list[ExportCheckFailure]
) -> Mapping[str, _ManifestItem]:
    """Manifest items mapped by their identifiers."""
    items: dict[str, _ManifestItem] = {}
    for element in package.iter():
        if local_name(element) != "item":
            continue
        item_id = element.get("id") or ""
        href = element.get("href") or ""
        if not item_id or not href:
            failures.append(
                ExportCheckFailure(
                    ExportCheckKind.MANIFEST,
                    "элемент манифеста без идентификатора или без адреса файла",
                )
            )
            continue
        if item_id in items:
            failures.append(
                ExportCheckFailure(
                    ExportCheckKind.MANIFEST,
                    f"идентификатор {item_id} встречается в манифесте дважды",
                )
            )
            continue
        items[item_id] = _ManifestItem(
            item_id=item_id,
            name=posixpath.normpath(posixpath.join(directory, href)),
            href=href,
            media_type=element.get("media-type") or "",
            properties=element.get("properties") or "",
        )
    if not items:
        failures.append(
            ExportCheckFailure(ExportCheckKind.MANIFEST, "манифест книги пуст")
        )
    return items


def _spine(
    package: etree._Element,
    *,
    manifest: Mapping[str, _ManifestItem],
    failures: list[ExportCheckFailure],
) -> tuple[_ManifestItem, ...]:
    """Reading-order documents; reference outside manifest is a failed check."""
    documents: list[_ManifestItem] = []
    for element in package.iter():
        if local_name(element) != "itemref":
            continue
        idref = element.get("idref") or ""
        item = manifest.get(idref)
        if item is None:
            failures.append(
                ExportCheckFailure(
                    ExportCheckKind.SPINE,
                    f"порядок чтения ссылается на {idref!r}, которого нет в манифесте",
                )
            )
            continue
        documents.append(item)
    if not documents:
        failures.append(
            ExportCheckFailure(ExportCheckKind.SPINE, "порядок чтения книги пуст")
        )
    return tuple(documents)


def _missing_manifest_files(
    manifest: Mapping[str, _ManifestItem], *, names: frozenset[str]
) -> list[ExportCheckFailure]:
    """Files declared by manifest but absent from the archive."""
    return [
        ExportCheckFailure(
            ExportCheckKind.RESOURCE,
            f"файл {item.name} объявлен в манифесте, но отсутствует в архиве",
        )
        for item in manifest.values()
        if item.name not in names
    ]


def _missing_metadata_record_files(
    package: etree._Element, *, directory: str, names: frozenset[str]
) -> list[ExportCheckFailure]:
    """Local metadata record files declared via OPF ``<link rel="record">`` but absent from archive."""
    base = posixpath.join(directory, _PACKAGE_FILE) if directory else _PACKAGE_FILE
    failures: list[ExportCheckFailure] = []
    for element in package.iter():
        if local_name(element) != "link":
            continue
        if "record" not in (element.get("rel") or "").split():
            continue
        href = (element.get("href") or "").strip()
        if not href or _is_external(href):
            continue
        path, _ = _resolve_target(href, base=base)
        if _match_known_path(path, names) is None:
            failures.append(
                ExportCheckFailure(
                    ExportCheckKind.RESOURCE,
                    f'файл метаданных {path} объявлен в <link rel="record">, но отсутствует в архиве',
                )
            )
    return failures


def _parsed_documents(
    archive: zipfile.ZipFile,
    *,
    manifest: Mapping[str, _ManifestItem],
    failures: list[ExportCheckFailure],
) -> Mapping[str, etree._Element]:
    """Parsed XHTML documents of the book by their archive paths."""
    documents: dict[str, etree._Element] = {}
    for item in manifest.values():
        if item.media_type != "application/xhtml+xml":
            continue
        root = _parse(archive, item.name)
        if root is None:
            failures.append(
                ExportCheckFailure(
                    ExportCheckKind.XHTML,
                    f"документ {item.name} не является корректным XHTML",
                )
            )
            continue
        documents[item.name] = root
        failures.extend(_duplicate_id_failures(item.name, root))
    return documents


def _duplicate_id_failures(
    name: str, root: etree._Element
) -> list[ExportCheckFailure]:
    """Duplicate identifiers within a single document."""
    seen: set[str] = set()
    failures: list[ExportCheckFailure] = []
    for element in root.iter():
        identifier = element.get("id")
        if identifier is None:
            continue
        if identifier in seen:
            failures.append(
                ExportCheckFailure(
                    ExportCheckKind.XHTML,
                    f"идентификатор {identifier} встречается в документе {name} дважды",
                )
            )
            continue
        seen.add(identifier)
    return failures


def _navigation_failures(
    *,
    manifest: Mapping[str, _ManifestItem],
    documents: Mapping[str, etree._Element],
    spine: Sequence[_ManifestItem],
) -> list[ExportCheckFailure]:
    """Presence and validity of the book table of contents."""
    navigations = [item for item in manifest.values() if "nav" in item.properties.split()]
    if not navigations:
        return [
            ExportCheckFailure(
                ExportCheckKind.NAVIGATION, "в манифесте книги не объявлен документ nav"
            )
        ]
    if len(navigations) > 1:
        return [
            ExportCheckFailure(
                ExportCheckKind.NAVIGATION,
                "в манифесте книги объявлено несколько документов nav",
            )
        ]
    root = documents.get(navigations[0].name)
    if root is None:
        return [
            ExportCheckFailure(
                ExportCheckKind.NAVIGATION,
                f"документ навигации {navigations[0].name} нельзя разобрать",
            )
        ]
    if not _toc_targets(root, base=navigations[0].name):
        return [
            ExportCheckFailure(
                ExportCheckKind.NAVIGATION, "оглавление книги не содержит ни одного пункта"
            )
        ]
    spine_names = {item.name for item in spine}
    return [
        ExportCheckFailure(
            ExportCheckKind.NAVIGATION,
            f"пункт оглавления ведёт на {target}, которого нет в порядке чтения",
        )
        for target in _toc_targets(root, base=navigations[0].name)
        if target not in spine_names
    ]


def _toc_targets(root: etree._Element, *, base: str) -> tuple[str, ...]:
    """Documents targeted by table of contents entries, in order of appearance."""
    targets: list[str] = []
    for navigation in root.iter():
        if local_name(navigation) != "nav":
            continue
        types = navigation.get(f"{{{_EPUB_NAMESPACE}}}type", "")
        if "toc" not in types.split():
            continue
        for element in navigation.iter():
            href = element.get("href") if local_name(element) == "a" else None
            if not href or _is_external(href):
                continue
            path, _ = _resolve_target(href, base=base)
            if path not in targets:
                targets.append(path)
    return tuple(targets)


def _reference_failures(
    *,
    documents: Mapping[str, etree._Element],
    names: frozenset[str],
    manifest: Mapping[str, _ManifestItem],
) -> list[ExportCheckFailure]:
    """Resolvability of internal links, footnote references, and image paths."""
    anchors = {
        name: {
            identifier
            for element in root.iter()
            if (identifier := element.get("id")) is not None
        }
        for name, root in documents.items()
    }
    declared = {item.name for item in manifest.values()}
    failures: list[ExportCheckFailure] = []
    for name, root in documents.items():
        for element in root.iter():
            tag = local_name(element)
            if tag == "a":
                failures.extend(
                    _link_failures(element, name=name, names=names, anchors=anchors)
                )
            elif tag == "img":
                failures.extend(
                    _image_failures(element, name=name, names=names, declared=declared)
                )
    return failures


def _link_failures(
    element: etree._Element,
    *,
    name: str,
    names: frozenset[str],
    anchors: Mapping[str, set[str]],
) -> list[ExportCheckFailure]:
    """Internal link that leads nowhere."""
    href = element.get("href")
    if not href or _is_external(href):
        return []
    path, fragment = _resolve_target(href, base=name)
    matched = _match_known_path(path, names)
    if matched is None:
        return [
            ExportCheckFailure(
                ExportCheckKind.LINK,
                f"ссылка {href} из документа {name} ведёт на отсутствующий файл {path}",
            )
        ]
    if fragment and fragment not in anchors.get(matched, frozenset()):
        return [
            ExportCheckFailure(
                ExportCheckKind.LINK,
                f"ссылка {href} из документа {name} ведёт на несуществующий "
                f"якорь {fragment}",
            )
        ]
    return []


def _image_failures(
    element: etree._Element,
    *,
    name: str,
    names: frozenset[str],
    declared: set[str],
) -> list[ExportCheckFailure]:
    """Image without a file in the archive or without declaration in the manifest."""
    source = element.get("src")
    if not source or _is_external(source):
        return []
    path, _ = _resolve_target(source, base=name)
    matched = _match_known_path(path, names)
    if matched is None:
        return [
            ExportCheckFailure(
                ExportCheckKind.RESOURCE,
                f"изображение {source} из документа {name} отсутствует в архиве",
            )
        ]
    if _match_known_path(path, declared) is None:
        return [
            ExportCheckFailure(
                ExportCheckKind.RESOURCE,
                f"изображение {source} из документа {name} не объявлено в манифесте",
            )
        ]
    return []


def _order_failures(
    *,
    spine: Sequence[_ManifestItem],
    documents: Mapping[str, etree._Element],
    expected: Sequence[str],
) -> list[ExportCheckFailure]:
    """Chapter order: matching between reading order and table of contents."""
    failures: list[ExportCheckFailure] = []
    actual = tuple(item.href for item in spine)
    if expected and actual != tuple(expected):
        failures.append(
            ExportCheckFailure(
                ExportCheckKind.CHAPTER_ORDER,
                f"порядок глав в книге {actual} не совпадает с ожидаемым "
                f"{tuple(expected)}",
            )
        )
    navigation = next(
        (
            (name, root)
            for name, root in documents.items()
            if _toc_targets(root, base=name)
        ),
        None,
    )
    if navigation is None:
        return failures
    name, root = navigation
    targets = _toc_targets(root, base=name)
    spine_names = tuple(item.name for item in spine)
    ordered = tuple(target for target in spine_names if target in set(targets))
    if targets != ordered:
        failures.append(
            ExportCheckFailure(
                ExportCheckKind.CHAPTER_ORDER,
                f"порядок глав в оглавлении {targets} не совпадает с порядком чтения "
                f"{ordered}",
            )
        )
    return failures


def _parse(archive: zipfile.ZipFile, name: str) -> etree._Element | None:
    """Parses an archive file as XML; unparseable file produces `None`."""
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    try:
        return etree.fromstring(archive.read(name), parser=parser)
    except (KeyError, OSError, zipfile.BadZipFile, etree.XMLSyntaxError):
        return None


def _element(
    tag: str,
    attributes: Mapping[str, str] | None = None,
    *,
    nsmap: Mapping[str | None, str] | None = None,
) -> etree._Element:
    """Element in XHTML or specified namespace with attributes."""
    qualified = tag if tag.startswith("{") else f"{{{_XHTML_NAMESPACE}}}{tag}"
    element = etree.Element(qualified, nsmap=dict(nsmap) if nsmap else None)
    for name, value in (attributes or {}).items():
        element.set(name, value)
    return element


def _sub(
    parent: etree._Element, tag: str, attributes: Mapping[str, str] | None = None
) -> etree._Element:
    """Creates a child element and appends it to the parent."""
    element = _element(tag, attributes)
    parent.append(element)
    return element


def _xhtml_document(*, title: str, language: str, stylesheet: str) -> etree._Element:
    """Book document scaffold: title, encoding, and stylesheet link."""
    root = _element(
        "html",
        {"lang": language, _XML_LANG: language},
        nsmap={None: _XHTML_NAMESPACE, "epub": _EPUB_NAMESPACE},
    )
    head = _sub(root, "head")
    _sub(head, "meta", {"charset": "utf-8"})
    _sub(head, "title").text = title
    _sub(head, "link", {"rel": "stylesheet", "type": "text/css", "href": stylesheet})
    _sub(root, "body")
    return root


def _serialize(root: etree._Element) -> bytes:
    """Serializes a book document along with XML declaration."""
    etree.cleanup_namespaces(root)
    return etree.tostring(
        root, xml_declaration=True, encoding="utf-8", pretty_print=False
    )


def _renders_units(block: DocumentBlock, *, nested: bool) -> bool:
    """Whether this block contributes its own reading unit.

    An empty footnote is only a shell around nested paragraphs. Any other block
    with text, an anchor, or no children still needs a unit, as do images and
    page breaks.
    """
    if block.type is BlockType.FOOTNOTE and not block.text:
        return False
    if block.text or _anchors(block) or not nested:
        return True
    return block.type in (BlockType.IMAGE, BlockType.PAGE_BREAK)


def _anchors(block: DocumentBlock) -> tuple[str, ...]:
    """Identifiers through which the book references the block."""
    return tuple(block.attributes.get("anchor_ids", "").split())


def _nestable(
    annotations: Sequence[InlineAnnotation],
) -> tuple[InlineAnnotation, ...]:
    """Markup suitable for constructing an element tree.

    Markup was extracted from valid XHTML and is usually properly nested. Intersections
    without strict containment cannot form a tree and are dropped: losing styling for a fragment
    is preferable to generating invalid XHTML.
    """
    ordered = sorted(annotations, key=lambda item: (item.start, -item.end))
    kept: list[InlineAnnotation] = []
    for annotation in ordered:
        if all(
            annotation.end <= previous.end or annotation.start >= previous.end
            for previous in kept
        ):
            kept.append(annotation)
    return tuple(kept)


def _append_range(
    host: etree._Element,
    text: str,
    annotations: Sequence[InlineAnnotation],
    *,
    start: int,
    end: int,
    state: _SectionState,
) -> None:
    """Text range along with markup annotations starting within it."""
    position = start
    index = 0
    while index < len(annotations):
        annotation = annotations[index]
        _append_text(host, text[position : annotation.start])
        element = _sub(
            host,
            _ANNOTATION_TAGS[annotation.type],
            _target_attributes(annotation, state),
        )
        nested = tuple(
            item for item in annotations[index + 1 :] if item.end <= annotation.end
        )
        _append_range(
            element,
            text,
            nested,
            start=annotation.start,
            end=annotation.end,
            state=state,
        )
        position = annotation.end
        index += 1 + len(nested)
    _append_text(host, text[position:end])


def _target_attributes(
    annotation: InlineAnnotation, state: _SectionState
) -> dict[str, str]:
    """Markup element attributes: link target and footnote reference marker."""
    if annotation.target is None:
        return {}
    attributes = {"href": _href_from_target(annotation.target, base=state.href)}
    if annotation.type is InlineAnnotationType.FOOTNOTE_REFERENCE:
        attributes[f"{{{_EPUB_NAMESPACE}}}type"] = "noteref"
    return attributes


def _href_from_target(target: str, *, base: str) -> str:
    """Link href relative to the chapter document.

    Importer normalizes internal links into "book resource path#fragment" format, i.e.
    relative to the package directory; inside a chapter document the address must be relative to the chapter.
    """
    if _is_external(target):
        return target
    path, separator, fragment = target.partition("#")
    if not path:
        return f"{separator}{fragment}"
    normalized = posixpath.normpath(path)
    if separator and normalized == posixpath.normpath(base):
        return f"#{fragment}"
    relative = _relative_href(base, normalized)
    return f"{relative}{separator}{fragment}" if separator else relative


def _append_text(host: etree._Element, text: str) -> None:
    """Appends text, converting block newlines into `<br/>`."""
    if not text:
        return
    parts = text.split("\n")
    _append_characters(host, parts[0])
    for part in parts[1:]:
        _sub(host, "br")
        _append_characters(host, part)


def _append_characters(host: etree._Element, text: str) -> None:
    """Appends characters to the tail of element content."""
    if not text:
        return
    if len(host):
        last = host[-1]
        last.tail = (last.tail or "") + text
    else:
        host.text = (host.text or "") + text


def _unwrap(element: etree._Element) -> None:
    """Replaces element with its children while preserving surrounding text."""
    parent = element.getparent()
    if parent is None:
        return
    index = parent.index(element)
    children = list(element)
    _insert_text(parent, index, element.text or "")
    for offset, child in enumerate(children):
        parent.insert(index + offset, child)
    tail = element.tail or ""
    if tail:
        if children:
            children[-1].tail = (children[-1].tail or "") + tail
        else:
            _insert_text(parent, index, tail)
    parent.remove(element)


def _insert_text(parent: etree._Element, index: int, text: str) -> None:
    """Appends text before the specified child position."""
    if not text:
        return
    if index == 0:
        parent.text = (parent.text or "") + text
    else:
        previous = parent[index - 1]
        previous.tail = (previous.tail or "") + text


def _paragraphs(text: str) -> tuple[str, ...]:
    """Text paragraphs: empty line separates paragraphs, single newline remains inline."""
    return tuple(part.strip() for part in text.split("\n\n") if part.strip())


def _is_russian_paragraph(text: str) -> bool:
    """Whether a paragraph is predominantly Russian, for styling parallel summaries."""
    letters = tuple(character for character in text if character.isalpha())
    if not letters:
        return False
    cyrillic = sum("\u0400" <= character <= "\u052F" for character in letters)
    return cyrillic / len(letters) > 0.5


def _normalize_previously_apostrophes(text: str) -> str:
    """Normalize English apostrophes and multi-word single-quoted phrases while keeping paired `'word'` intact."""
    return _normalize_english_apostrophes(text)


def _previously_heading(previous_title: str) -> str:
    """Heading for previous chapter summary in original language (PRD § 19.2)."""
    title = previous_title.strip()
    if not title:
        return "Previously"
    if title.lower().startswith("chapter"):
        return f"Previously in {title}"
    if _looks_like_chapter_number(title):
        return f"Previously in Chapter {title}"
    return f"Previously in {title}"


def _looks_like_chapter_number(title: str) -> bool:
    """Whether the section is titled solely with a number (Arabic or Roman)."""
    candidate = title.rstrip(".").strip()
    if candidate.isdigit():
        return True
    return bool(candidate) and set(candidate.upper()) <= set("IVXLCDM")


def _unique_id(candidate: str, used: set[str]) -> str:
    """Identifier unique within the document."""
    identifier = candidate
    suffix = 1
    while identifier in used:
        suffix += 1
        identifier = f"{candidate}-{suffix}"
    used.add(identifier)
    return identifier


def _unique_resource_name(candidate: str, used: set[str]) -> str:
    """Reserve a generated book resource without replacing an author resource."""
    stem, extension = posixpath.splitext(candidate)
    result = candidate
    suffix = 1
    while result in used:
        suffix += 1
        result = f'{stem}-{suffix}{extension}'
    used.add(result)
    return result


def _is_empty_non_media_element(element: etree._Element) -> bool:
    """Whether ``element`` carries no visible text (ignoring whitespace/NBSP) and no img/svg."""
    if any(local_name(node) in {"img", "svg"} for node in element.iter()):
        return False
    return not "".join(element.itertext()).replace("\xa0", "").strip()


def _is_empty_opaque_pagebreak(element: etree._Element) -> bool:
    """Whether an opaque element is an empty ``p.pagebreak`` or ``div.pagebreak``."""
    if local_name(element) not in {"p", "div"}:
        return False
    classes = set((element.get("class") or "").split())
    epub_types = set((element.get(f"{{{_EPUB_NAMESPACE}}}type") or "").split())
    if "pagebreak" not in classes and "pagebreak" not in epub_types:
        return False
    return _is_empty_non_media_element(element)


def _contains_id(element: etree._Element, identifier: str) -> bool:
    """Whether identifier exists on the element itself or within its subtree."""
    return any(node.get("id") == identifier for node in element.iter())


def _in_xhtml_namespace(element: etree._Element) -> etree._Element:
    """Ensures copied markup conforms to the XHTML namespace.

    Editions lacking a declared namespace do occur; without adjustment such fragments
    serialize with empty `xmlns` and cease to be part of the book document.
    """
    for node in element.iter():
        if isinstance(node.tag, str) and not node.tag.startswith("{"):
            node.tag = f"{{{_XHTML_NAMESPACE}}}{node.tag}"
        node.attrib.pop("summary", None)
    return element


def _element_at(root: etree._Element, structural_path: str) -> etree._Element | None:
    """Document element at importer's structural path (ALG-01)."""
    steps = [step for step in structural_path.split("/") if step]
    if not steps:
        return None
    current = root
    first = _parse_step(steps[0])
    if first is None or local_name(current) != first[0] or first[1] != 1:
        return None
    for step in steps[1:]:
        parsed = _parse_step(step)
        if parsed is None:
            return None
        tag, index = parsed
        current = _nth_child(current, tag=tag, index=index)
        if current is None:
            return None
    return current


def _parse_step(step: str) -> tuple[str, int] | None:
    """Structural path step formatted like `div[2]`; other steps are not supported."""
    tag, separator, rest = step.partition("[")
    if not separator or not rest.endswith("]") or not tag.isidentifier():
        return None
    position = rest[:-1]
    return (tag, int(position)) if position.isdigit() else None


def _nth_child(
    parent: etree._Element, *, tag: str, index: int
) -> etree._Element | None:
    """1-based `index`-th child with the specified tag name."""
    seen = 0
    for child in parent:
        if local_name(child) != tag:
            continue
        seen += 1
        if seen == index:
            return child
    return None


def _resolve_target(href: str, *, base: str) -> tuple[str, str]:
    """Resolves link target into a (archive_path, fragment) pair."""
    path, _, fragment = href.partition("#")
    if not path:
        return base, fragment
    directory = posixpath.dirname(base)
    return posixpath.normpath(posixpath.join(directory, path)), fragment


def _relative_href(base: str, target: str) -> str:
    """Path to target book file relative to `base` document."""
    directory = posixpath.dirname(base)
    return posixpath.relpath(target, directory) if directory else target


def _is_external(href: str) -> bool:
    """Whether the address points outside the book."""
    scheme, separator, _ = href.partition(":")
    return bool(separator) and scheme.isalpha()


def _contained_name(resource_path: str) -> str:
    """File path inside package directory; traversing outside is forbidden."""
    normalized = posixpath.normpath(resource_path.replace("\\", "/").strip())
    if not normalized or normalized.startswith(("/", "..")):
        raise EpubExportFatalError(
            f"путь {resource_path!r} ведёт за пределы каталога книги"
        )
    return normalized


def _media_type(href: str) -> str:
    """Content media type for a book file based on its extension."""
    return _MEDIA_TYPES.get(posixpath.splitext(href)[1].lower(), "application/octet-stream")


#: Media types of files generated directly by the exporter. Book resource types are sourced
#: from the canonical model and therefore not listed here.
_MEDIA_TYPES: Mapping[str, str] = {
    ".xhtml": "application/xhtml+xml",
    ".html": "application/xhtml+xml",
    ".htm": "application/xhtml+xml",
    ".css": "text/css",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".otf": "font/otf",
    ".ttf": "font/ttf",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".js": "application/javascript",
    ".xml": "application/xml",
}


__all__ = [
    "EpubExportWriter",
    "ExportCheckFailure",
    "ExportCheckKind",
    "verify_exported_epub",
]
