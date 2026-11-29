"""Canonical book representation: document, sections, blocks, and resources.

The model is independent of EPUB (PRD § 7): after import, all remaining application
logic operates solely on these entities. `DocumentBlock` is the unit of display,
processing result, and regeneration; it is never split or merged (ADR § 3).
Segments are markup inside a block (offsets and a sentence index), not a division
of the block into smaller blocks.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from linguary.domain.errors import (
    DocumentStructureError,
    UnknownBlockError,
    UnknownBlockTypeError,
)
from linguary.domain.identifiers import build_block_id


class BlockType(StrEnum):
    """Supported structural block types (PRD § 7)."""

    PARAGRAPH = "Paragraph"
    HEADING = "Heading"
    QUOTE = "Quote"
    LIST_ITEM = "ListItem"
    IMAGE = "Image"
    FOOTNOTE = "Footnote"
    POEM = "Poem"
    TABLE = "Table"
    PAGE_BREAK = "PageBreak"
    OTHER = "Other"

    @classmethod
    def parse(cls, value: str) -> BlockType:
        """Parses a block type from an external representation.

        An unknown construct is never turned into a block silently: the importer must either
        map it to a supported type or to `Other`.
        """
        try:
            return cls(value)
        except ValueError as error:
            raise UnknownBlockTypeError(f"неизвестный тип блока: {value!r}") from error


class InlineAnnotationType(StrEnum):
    """Basic inline annotations within block text (PRD § 7)."""

    ITALIC = "Italic"
    BOLD = "Bold"
    EMPHASIS = "Emphasis"
    LINK = "Link"
    FOOTNOTE_REFERENCE = "FootnoteReference"

    @property
    def requires_target(self) -> bool:
        """Annotation meaningless without a destination target."""
        return self in (InlineAnnotationType.LINK, InlineAnnotationType.FOOTNOTE_REFERENCE)


class SupportStatus(StrEnum):
    """Support status of the original EPUB construct (PRD § 6)."""

    SUPPORTED = "SUPPORTED"
    PRESERVE_OPAQUE = "PRESERVE_OPAQUE"
    DROP_WITH_WARNING = "DROP_WITH_WARNING"
    FATAL = "FATAL"


class SectionRole(StrEnum):
    """Semantic role of a spine section within a canonical document."""

    COVER = "cover"
    FRONT_MATTER = "front_matter"
    PART_DIVIDER = "part_divider"
    STORY_CHAPTER = "story_chapter"
    NOTES = "notes"
    BACK_MATTER = "back_matter"
    PROMO_INSERT = "promo_insert"
    PREVIEW_EXCERPT = "preview_excerpt"


@dataclass(frozen=True, slots=True)
class InlineAnnotation:
    """Markup of a block text span with offsets within the text itself.

    `DocumentBlock.text` is stored without XHTML, so formatting is described separately
    by a half-open interval `[start, end)` and restored by the exporter.
    """

    type: InlineAnnotationType
    start: int
    end: int
    target: str | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise DocumentStructureError("начало встроенной разметки не может быть отрицательным")
        if self.end <= self.start:
            raise DocumentStructureError("встроенная разметка не может быть пустой")
        if self.type.requires_target and not self.target:
            raise DocumentStructureError(f"разметка {self.type} требует адреса назначения")


@dataclass(frozen=True, slots=True)
class SourceReference:
    """Link between a block and source XHTML: resource path and structural path within it."""

    resource_path: str
    structural_path: str
    element_id: str | None = None

    def __post_init__(self) -> None:
        if not self.resource_path.strip():
            raise DocumentStructureError("путь к исходному ресурсу блока пуст")
        if not self.structural_path.strip():
            raise DocumentStructureError("структурный путь блока пуст")


@dataclass(frozen=True, slots=True)
class BlockSegment:
    """Half-open markup span inside one block, not a separate block.

    Offsets refer to `DocumentBlock.text`. Spans of the same sentence share
    `sentence_index`. A zero-length span exists only as the derived cover of an
    empty block; stored segments are rejected when empty.
    """

    start: int
    end: int
    sentence_index: int = 0

    def __post_init__(self) -> None:
        if self.start < 0:
            raise DocumentStructureError("начало сегмента не может быть отрицательным")
        if self.end < self.start:
            raise DocumentStructureError("конец сегмента раньше его начала")
        if self.sentence_index < 0:
            raise DocumentStructureError("индекс предложения не может быть отрицательным")


def _stored_block_segments(
    text: str, segments: tuple[BlockSegment, ...]
) -> tuple[BlockSegment, ...]:
    """Checks that segments cover `text` and drops a single covering segment.

    An empty tuple means one span over the whole text. One explicit covering
    segment is that same default, so it is not stored separately.
    """
    if not segments:
        return ()
    stored = tuple(segments)
    offset = 0
    length = len(text)
    for segment in stored:
        if segment.end <= segment.start:
            raise DocumentStructureError("сегмент не может быть пустым")
        if segment.start != offset or segment.end > length:
            raise DocumentStructureError("сегменты блока должны непрерывно покрывать текст")
        offset = segment.end
    if offset != length:
        raise DocumentStructureError("сегменты блока должны непрерывно покрывать текст")
    if len(stored) == 1:
        return ()
    return stored


@dataclass(frozen=True, slots=True)
class DocumentBlock:
    """Stable unit of source text and processing results.

    `parent_id` describes nesting for lists, footnotes, and compound blocks; `attributes`
    stores technical import properties that do not affect text. `segments` is markup
    inside this block: an empty tuple means one span over the whole text.
    """

    id: str
    section_id: str
    type: BlockType
    order: int
    text: str
    source_reference: SourceReference
    support_status: SupportStatus = SupportStatus.SUPPORTED
    inline_annotations: tuple[InlineAnnotation, ...] = ()
    parent_id: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)
    segments: tuple[BlockSegment, ...] = ()

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise DocumentStructureError("идентификатор блока пуст")
        if not self.section_id.strip():
            raise DocumentStructureError("блок не привязан к разделу")
        if not isinstance(self.type, BlockType):
            raise UnknownBlockTypeError(f"неизвестный тип блока: {self.type!r}")
        if self.order < 0:
            raise DocumentStructureError("порядковый номер блока не может быть отрицательным")
        if self.support_status is SupportStatus.FATAL:
            raise DocumentStructureError(
                "блок со статусом FATAL не существует: такой EPUB импортировать нельзя"
            )
        if self.parent_id == self.id:
            raise DocumentStructureError("блок не может быть родителем самому себе")
        for annotation in self.inline_annotations:
            if annotation.end > len(self.text):
                raise DocumentStructureError(
                    "встроенная разметка выходит за пределы текста блока"
                )
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))
        object.__setattr__(self, "segments", _stored_block_segments(self.text, self.segments))

    @classmethod
    def create(
        cls,
        *,
        document_id: str,
        section_id: str,
        type: BlockType,
        order: int,
        text: str,
        source_reference: SourceReference,
        support_status: SupportStatus = SupportStatus.SUPPORTED,
        inline_annotations: tuple[InlineAnnotation, ...] = (),
        parent_id: str | None = None,
        attributes: Mapping[str, str] | None = None,
        segments: tuple[BlockSegment, ...] = (),
    ) -> DocumentBlock:
        """Creates a block with a stable identifier (PRD § 8)."""
        return cls(
            id=build_block_id(
                document_id=document_id,
                source_resource_path=source_reference.resource_path,
                structural_path=source_reference.structural_path,
            ),
            section_id=section_id,
            type=type,
            order=order,
            text=text,
            source_reference=source_reference,
            support_status=support_status,
            inline_annotations=inline_annotations,
            parent_id=parent_id,
            attributes=attributes or {},
            segments=segments,
        )

    @property
    def segment_spans(self) -> tuple[BlockSegment, ...]:
        """Spans covering the block text.

        Stored segments are markup inside the block. When none are stored, the block
        is one span `[0, len(text))` with sentence index 0.
        """
        if self.segments:
            return self.segments
        return (BlockSegment(0, len(self.text), 0),)


#: Blocks that do not turn a notes page into a chapter: its heading and page breaks.
_NOTES_PAGE_EXTRAS = frozenset({BlockType.HEADING, BlockType.PAGE_BREAK})

#: Blocks that carry content even without text.
_CONTENT_WITHOUT_TEXT = frozenset({BlockType.IMAGE, BlockType.TABLE})

#: Prose blocks. Only a non-empty block of one of these types counts as text.
_TEXT_BLOCK_TYPES = frozenset(
    {
        BlockType.PARAGRAPH,
        BlockType.POEM,
        BlockType.QUOTE,
        BlockType.LIST_ITEM,
    }
)


@dataclass(frozen=True, slots=True)
class DocumentSection:
    """A book chapter: a single XHTML document in spine reading order (PRD § 6)."""

    id: str
    document_id: str
    title: str
    order: int
    source_resource_path: str
    blocks: tuple[DocumentBlock, ...] = ()

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise DocumentStructureError("идентификатор раздела пуст")
        if self.order < 0:
            raise DocumentStructureError("порядковый номер раздела не может быть отрицательным")
        known_ids: set[str] = set()
        orders: set[int] = set()
        for block in self.blocks:
            if block.section_id != self.id:
                raise DocumentStructureError(
                    f"блок {block.id} принадлежит другому разделу: {block.section_id}"
                )
            if block.id in known_ids:
                raise DocumentStructureError(f"идентификатор блока повторяется: {block.id}")
            if block.order in orders:
                raise DocumentStructureError(
                    f"порядковый номер блока повторяется в разделе {self.id}: {block.order}"
                )
            known_ids.add(block.id)
            orders.add(block.order)
        for block in self.blocks:
            if block.parent_id is not None and block.parent_id not in known_ids:
                raise DocumentStructureError(
                    f"родительский блок {block.parent_id} отсутствует в разделе {self.id}"
                )

    @property
    def ordered_blocks(self) -> tuple[DocumentBlock, ...]:
        """Section blocks in the order of the source document."""
        return tuple(sorted(self.blocks, key=lambda block: block.order))

    @property
    def is_notes_only(self) -> bool:
        """Whether the section consists solely of footnotes and endnotes.

        Such a document is a notes page (`notes.xhtml`) rather than a chapter: its text
        is translated, but it receives no prior chapter summary, `Before You Read`, or
        chapter markup, and is not treated as the prior chapter for subsequent sections
        (PRD § 19.1, § 19.2). The page heading, page breaks, and empty technical blocks
        do not affect this decision: what matters is that there is nothing else to read on the page.
        """
        has_notes = False
        for block in self.blocks:
            if block.parent_id is not None:
                continue
            if block.type is BlockType.FOOTNOTE:
                has_notes = True
            elif block.type in _NOTES_PAGE_EXTRAS:
                continue
            elif block.text.strip() or block.type in _CONTENT_WITHOUT_TEXT:
                return False
        return has_notes

    def block(self, block_id: str) -> DocumentBlock:
        """Section block by identifier."""
        for block in self.blocks:
            if block.id == block_id:
                return block
        raise UnknownBlockError(f"блок {block_id} отсутствует в разделе {self.id}")


@dataclass(frozen=True, slots=True)
class DocumentResource:
    """Book resource: image, font, stylesheet, or other file required by the exporter."""

    id: str
    source_path: str
    media_type: str
    support_status: SupportStatus = SupportStatus.SUPPORTED

    def __post_init__(self) -> None:
        if not self.source_path.strip():
            raise DocumentStructureError("путь к ресурсу пуст")
        if not self.media_type.strip():
            raise DocumentStructureError(f"тип содержимого ресурса {self.source_path} не задан")


@dataclass(frozen=True, slots=True)
class BookMetadata:
    """Book metadata read during import."""

    title: str
    authors: tuple[str, ...] = ()
    identifier: str | None = None
    publisher: str | None = None
    rights: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise DocumentStructureError("название книги пусто")


@dataclass(frozen=True, slots=True)
class CanonicalDocument:
    """Internal book model independent of EPUB.

    The document identifier matches the book identifier: one book, one document.
    """

    id: str
    metadata: BookMetadata
    source_language: str
    target_language: str
    sections: tuple[DocumentSection, ...] = ()
    resources: tuple[DocumentResource, ...] = ()
    _section_roles_cache: Mapping[str, SectionRole] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise DocumentStructureError("идентификатор документа пуст")
        if not self.source_language.strip() or not self.target_language.strip():
            raise DocumentStructureError("языки книги не заданы")
        if self.source_language == self.target_language:
            raise DocumentStructureError("исходный и целевой языки книги совпадают")
        section_ids: set[str] = set()
        orders: set[int] = set()
        for section in self.sections:
            if section.document_id != self.id:
                raise DocumentStructureError(
                    f"раздел {section.id} принадлежит другому документу: {section.document_id}"
                )
            if section.id in section_ids:
                raise DocumentStructureError(f"идентификатор раздела повторяется: {section.id}")
            if section.order in orders:
                raise DocumentStructureError(
                    f"порядковый номер раздела повторяется: {section.order}"
                )
            section_ids.add(section.id)
            orders.add(section.order)

    @property
    def ordered_sections(self) -> tuple[DocumentSection, ...]:
        """Sections in reading order."""
        return tuple(sorted(self.sections, key=lambda section: section.order))

    def section(self, section_id: str) -> DocumentSection:
        """Section by identifier."""
        for section in self.sections:
            if section.id == section_id:
                return section
        raise UnknownBlockError(f"раздел {section_id} отсутствует в документе {self.id}")

    def blocks(self) -> Iterator[DocumentBlock]:
        """All book blocks in reading order."""
        for section in self.ordered_sections:
            yield from section.ordered_blocks

    def block(self, block_id: str) -> DocumentBlock:
        """Book block by identifier."""
        for block in self.blocks():
            if block.id == block_id:
                return block
        raise UnknownBlockError(f"блок {block_id} отсутствует в документе {self.id}")

    def section_role(self, section: DocumentSection) -> SectionRole:
        """Semantic role of `section` in this document."""
        return section_role(section, self)

    def is_non_story_section(self, section: DocumentSection) -> bool:
        """Whether `section` is outside main story chapters and notes pages."""
        return is_non_story_section(section, self)

    def is_front_matter(self, section: DocumentSection) -> bool:
        """Whether the section is classified as front matter."""
        return is_front_matter(section, self)

    def is_cover_section(self, section: DocumentSection) -> bool:
        """Whether the section is the book cover."""
        return is_cover_section(section)

    def is_part_divider(self, section: DocumentSection) -> bool:
        """Whether the section is a standalone part/book/act divider page."""
        return is_part_divider(section)

    def has_meaningful_part_title(self, section: DocumentSection) -> bool:
        """Whether the section is a part divider carrying a meaningful subtitle."""
        return has_meaningful_part_title(section)


_FRONT_MATTER_FILENAMES = frozenset(
    {
        "cover",
        "title",
        "titlepage",
        "title_page",
        "half_title",
        "halftitle",
        "copyright",
        "imprint",
        "dedication",
        "epigraph",
        "toc",
        "nav",
        "colophon",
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
        "dedication",
        "посвящение",
        "imprint",
        "выходные данные",
    }
)

_FRONT_MATTER_MARKERS = frozenset(
    {
        "contents",
        "table of contents",
        "toc",
        "оглавление",
        "содержание",
        "copyright",
        "isbn",
        "all rights reserved",
        "все права защищены",
        "imprint",
        "colophon",
        "dedication",
        "посвящение",
    }
)

_STORY_CHAPTER_PATTERNS = (
    re.compile(r"\b(chapter|глава|часть)\b", re.IGNORECASE),
    re.compile(r"\b(book|книга)\s+([0-9ivxlcdm]+|\w+)\b", re.IGNORECASE),
    re.compile(r"\b(prologue|пролог)\b", re.IGNORECASE),
    re.compile(r"\b(act|акт)\s+([0-9ivxlcdm]+|\w+)\b", re.IGNORECASE),
    re.compile(r"\b(scene|сцена)\s+([0-9ivxlcdm]+|\w+)\b", re.IGNORECASE),
    re.compile(r"\b(epilogue|эпилог)\b", re.IGNORECASE),
)


def _is_story_chapter(section: DocumentSection) -> bool:
    if section.is_notes_only:
        return False
    title_norm = section.title.strip().casefold().strip("\"'«»")
    headings = [
        b.text.strip().casefold()
        for b in section.blocks
        if b.type is BlockType.HEADING and b.text.strip()
    ]
    texts_to_check = [title_norm, *headings]
    for text in texts_to_check:
        for pattern in _STORY_CHAPTER_PATTERNS:
            if pattern.search(text):
                return True
    return False


_PART_DIVIDER_PATTERN = re.compile(
    r"\b(part|часть|book|книга|act|акт|volume|том)\s+"
    r"([0-9ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"first|second|third|fourth|fifth|первая|вторая|третья|четвёртая|четвертая|пятая)\b",
    re.IGNORECASE,
)

_NON_DIVIDER_CHAPTER_PATTERNS = (
    re.compile(r"\b(chapter|глава)\b", re.IGNORECASE),
    re.compile(r"\b(prologue|пролог)\b", re.IGNORECASE),
    re.compile(r"\b(epilogue|эпилог)\b", re.IGNORECASE),
    re.compile(r"\b(scene|сцена)\s+([0-9ivxlcdm]+|\w+)\b", re.IGNORECASE),
)

_PART_DIVIDER_MAX_TEXT_BLOCKS = 3
_PART_DIVIDER_MAX_CHARS = 200


def _collapse_spaces(text: str) -> str:
    return " ".join(text.split())


def is_part_divider(section: DocumentSection) -> bool:
    """Whether the section is a standalone part/book/act title divider without story prose.

    Novels frequently place a short title page between parts ("PART TWO / Mary, Queen of Snots").
    Such a page is kept in the exported book in its original position, but should not be analyzed
    as a story chapter or interrupt the 'Previously in...' recap chain.
    """
    if section.is_notes_only or is_cover_section(section):
        return False

    title_norm = _collapse_spaces(section.title).casefold().strip("\"'«»")
    headings = [
        _collapse_spaces(b.text).casefold()
        for b in section.blocks
        if b.type is BlockType.HEADING and b.text.strip()
    ]
    text_blocks = [
        b for b in section.blocks if b.type in _TEXT_BLOCK_TYPES and b.text.strip()
    ]

    if text_blocks:
        # A section with both headings and prose blocks is treated as content, not a bare divider.
        if headings:
            return False
        if len(text_blocks) > _PART_DIVIDER_MAX_TEXT_BLOCKS:
            return False
        stripped_texts = [_collapse_spaces(b.text) for b in text_blocks]
        total_chars = sum(len(text) for text in stripped_texts)
        if total_chars > _PART_DIVIDER_MAX_CHARS:
            return False
        joined_norm = " ".join(stripped_texts).casefold()
        matches_title = bool(title_norm) and joined_norm == title_norm
        if not matches_title and any(text.endswith(".") for text in stripped_texts):
            return False
        candidates = [title_norm, joined_norm, *(text.casefold() for text in stripped_texts)]
    else:
        candidates = [title_norm, *headings]

    if any(
        pattern.search(text)
        for text in candidates
        for pattern in _NON_DIVIDER_CHAPTER_PATTERNS
    ):
        return False

    return any(_PART_DIVIDER_PATTERN.search(text) for text in candidates)


def has_meaningful_part_title(section: DocumentSection) -> bool:
    """Whether a standalone part divider has meaningful title words beyond the part marker."""
    if not is_part_divider(section):
        return False

    candidates = [
        _collapse_spaces(section.title),
        *(
            _collapse_spaces(block.text)
            for block in section.blocks
            if block.type is BlockType.HEADING or block.type in _TEXT_BLOCK_TYPES
        ),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        remainder = _PART_DIVIDER_PATTERN.sub(" ", candidate)
        if any(char.isalpha() for char in remainder):
            return True
    return False


_COPYRIGHT_TITLES = frozenset(
    {
        "copyright",
        "colophon",
        "imprint",
        "выходные данные",
        "авторские права",
    }
)

_PROTECTED_EDITORIAL_STEMS = frozenset(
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

_PROTECTED_EDITORIAL_TITLES = frozenset(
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
        "copyright",
        "colophon",
        "imprint",
        "выходные данные",
        "авторские права",
        "epigraph",
        "эпиграф",
    }
)

_TITLE_PAGE_STEMS = frozenset(
    {"title", "titlepage", "title_page", "halftitle", "half_title"}
)

_TITLE_PAGE_STEM_TOKENS = frozenset({"title", "titlepage", "halftitle"})

_TITLE_PAGE_TITLES = frozenset(
    {
        "title",
        "title page",
        "titlepage",
        "half title",
        "half-title",
        "титул",
        "титульный лист",
    }
)

_BACK_MATTER_STEMS = frozenset(
    {
        "also_by",
        "alsoby",
        "about_the_author",
        "abouttheauthor",
        "about_author",
        "acknowledgments",
        "acknowledgements",
        "permissions",
        "glossary",
        "bibliography",
        "index",
        "credits",
        "colophon",
        "copyright",
        "imprint",
        "contents",
        "toc",
        "tableofcontents",
        "table_of_contents",
    }
)

_BACK_MATTER_STEM_TOKENS = frozenset(
    {
        "alsoby",
        "acknowledgments",
        "acknowledgements",
        "permissions",
        "glossary",
        "bibliography",
        "index",
        "credits",
        "colophon",
        "copyright",
        "imprint",
        "contents",
        "toc",
    }
)

_BACK_MATTER_TITLE_PATTERNS = (
    re.compile(r"\b(?:also\s+by|other\s+books\s+by)\b", re.IGNORECASE),
    re.compile(r"\babout\s+the\s+authors?\b|\bоб\s+авторе\b", re.IGNORECASE),
    re.compile(r"\backnowledg(?:e)?ments\b|\bблагодарности\b", re.IGNORECASE),
    re.compile(r"\b(?:copyright|colophon|permissions|glossary|bibliography|index|credits|imprint)\b", re.IGNORECASE),
    re.compile(r"\b(?:table\s+of\s+contents|contents|toc|оглавление|содержание|авторские\s+права|выходные\s+данные)\b", re.IGNORECASE),
)

_PROMO_STEMS = frozenset(
    {
        "promo",
        "advert",
        "advertisement",
        "adcard",
        "publisher_promo",
        "about_the_publisher",
        "pottermore",
    }
)

_PROMO_STEM_TOKENS = frozenset(
    {"promo", "advert", "advertisement", "adcard", "pottermore"}
)

_URL_OR_DOMAIN_RE = re.compile(
    r"(?:https?://\S+|www\.[\w.-]+\.[a-z]{2,}|\b[\w-]+\.(?:com|org|net|co\.uk|io|edu|gov)\b)",
    re.IGNORECASE,
)

_BARE_DOMAIN_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?[\w-]+\.(?:com|org|net|co\.uk)/?$",
    re.IGNORECASE,
)

_STRONG_PROMO_RE = re.compile(
    r"\b(?:pottermore|newsletter|e-?books?|sign\s+up|online\s+(?:experience|shop|store)|"
    r"official\s+(?:shop|store)|about\s+the\s+publisher|advert(?:isement|ising)?)\b",
    re.IGNORECASE,
)

_BOUNDARY_CTA_RE = re.compile(r"\b(?:visit|discover|shop)\b", re.IGNORECASE)

_BOUNDARY_CTA_CONTEXT_RE = re.compile(
    r"\b(?:website|site|online|store|editions?|newsletter|e-?books?|pottermore|publisher|series)\b",
    re.IGNORECASE,
)

_MID_BOOK_PUBLISHER_RE = re.compile(
    r"\b(?:shop|e-?books?|newsletter|official|publisher|series|pottermore|copyright)\b",
    re.IGNORECASE,
)

_PREVIEW_MARKER_RE = re.compile(
    r"\b(?:preview|excerpt|sneak\s+peek|sample\s+chapter|read\s+on\s+for|extract\s+from)\b",
    re.IGNORECASE,
)

_CHAPTER_ONE_RESET_RE = re.compile(
    r"\b(?:chapter|глава)\s+(?:1|i|one|первая)\b|\b(?:prologue|пролог)\b",
    re.IGNORECASE,
)

_CHAPTER_NUMBER_RE = re.compile(
    r"\b(?:chapter|глава)\s+([0-9]+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    re.IGNORECASE,
)

_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def _parse_chapter_token(token: str) -> int | None:
    lowered = token.casefold()
    if lowered.isdigit():
        return int(lowered)
    if lowered in _WORD_NUMBERS:
        return _WORD_NUMBERS[lowered]
    if all(ch in _ROMAN_VALUES for ch in lowered):
        total = 0
        prev = 0
        for ch in reversed(lowered):
            val = _ROMAN_VALUES[ch]
            if val < prev:
                total -= val
            else:
                total += val
                prev = val
        return total if total > 0 else None
    return None


def _extract_chapter_number(section: DocumentSection) -> int | None:
    title_norm, headings = _section_title_and_headings(section)
    for text in (title_norm, *headings):
        match = _CHAPTER_NUMBER_RE.search(text)
        if match is not None:
            parsed = _parse_chapter_token(match.group(1))
            if parsed is not None:
                return parsed
    return None

_PROMO_MAX_TEXT_BLOCKS = 8
_PROMO_MAX_CHARS = 1500
_PREVIEW_MIN_CHAPTERS = 1
_PREVIEW_MAX_CHAPTERS = 3
_PREVIEW_MAX_INTERNAL_CLUSTERS = 1


def _section_stem_and_tokens(section: DocumentSection) -> tuple[str, set[str]]:
    filename = section.source_resource_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = filename.rsplit(".", 1)[0].casefold()
    tokens = {tok for tok in re.split(r"[-_\s]+", stem) if tok}
    return stem, tokens


def _section_title_and_headings(section: DocumentSection) -> tuple[str, list[str]]:
    title_norm = _collapse_spaces(section.title).casefold().strip("\"'«»")
    headings = [
        _collapse_spaces(b.text).casefold().strip("\"'«»")
        for b in section.blocks
        if b.type is BlockType.HEADING and b.text.strip()
    ]
    return title_norm, headings


def _section_text_blocks(section: DocumentSection) -> list[DocumentBlock]:
    return [
        b
        for b in section.blocks
        if b.type in _TEXT_BLOCK_TYPES and b.text.strip()
    ]


def _is_promo_filename(stem: str, stem_tokens: set[str]) -> bool:
    return stem in _PROMO_STEMS or bool(stem_tokens & _PROMO_STEM_TOKENS)


def _is_copyright_section(section: DocumentSection) -> bool:
    stem, stem_tokens = _section_stem_and_tokens(section)
    if _is_promo_filename(stem, stem_tokens):
        return False
    if stem in {"copyright", "imprint", "colophon"} or bool(
        stem_tokens & {"copyright", "imprint", "colophon"}
    ):
        return True
    title_norm, headings = _section_title_and_headings(section)
    if title_norm in _COPYRIGHT_TITLES or any(h in _COPYRIGHT_TITLES for h in headings):
        return True
    text_blocks = _section_text_blocks(section)
    sample = " ".join([title_norm, *headings, *(b.text.casefold() for b in text_blocks[:5])])
    if "pottermore" in sample and "isbn" not in sample and "all rights reserved" not in sample:
        return False
    return any(
        marker in sample
        for marker in ("copyright", "©", "isbn", "all rights reserved", "все права защищены")
    )


def _is_protected_editorial_front(section: DocumentSection) -> bool:
    stem, stem_tokens = _section_stem_and_tokens(section)
    if _is_promo_filename(stem, stem_tokens):
        return False
    if stem in _PROTECTED_EDITORIAL_STEMS or bool(stem_tokens & _PROTECTED_EDITORIAL_STEMS):
        return True
    title_norm, headings = _section_title_and_headings(section)
    if title_norm in _PROTECTED_EDITORIAL_TITLES or any(
        h in _PROTECTED_EDITORIAL_TITLES for h in headings
    ):
        return True
    text_blocks = _section_text_blocks(section)
    sample = " ".join([title_norm, *headings, *(b.text.casefold() for b in text_blocks[:5])])
    if "pottermore" in sample and "isbn" not in sample and "all rights reserved" not in sample:
        return False
    return any(
        marker in sample
        for marker in ("©", "isbn", "all rights reserved", "все права защищены")
    )


def _is_back_matter_marker(section: DocumentSection) -> bool:
    stem, stem_tokens = _section_stem_and_tokens(section)
    if _is_promo_filename(stem, stem_tokens):
        return False
    if stem in _BACK_MATTER_STEMS or bool(stem_tokens & _BACK_MATTER_STEM_TOKENS):
        return True
    title_norm, headings = _section_title_and_headings(section)
    for text in (title_norm, *headings):
        if any(pattern.search(text) for pattern in _BACK_MATTER_TITLE_PATTERNS):
            return True
    return _is_copyright_section(section)


def _is_explicit_cover(section: DocumentSection) -> bool:
    if section.is_notes_only:
        return False
    stem, stem_tokens = _section_stem_and_tokens(section)
    if stem == "cover" or stem.startswith("cover") or "cover" in stem_tokens:
        return True
    title_norm, headings = _section_title_and_headings(section)
    return title_norm == "cover" or any(h == "cover" for h in headings)


def _is_explicit_title_page(section: DocumentSection) -> bool:
    if section.is_notes_only or is_part_divider(section) or _is_story_chapter(section):
        return False
    stem, stem_tokens = _section_stem_and_tokens(section)
    if stem in _TITLE_PAGE_STEMS or bool(stem_tokens & _TITLE_PAGE_STEM_TOKENS):
        return True
    title_norm, headings = _section_title_and_headings(section)
    return title_norm in _TITLE_PAGE_TITLES or any(h in _TITLE_PAGE_TITLES for h in headings)


def _is_explicit_preview_marker(section: DocumentSection) -> bool:
    if section.is_notes_only:
        return False
    _, stem_tokens = _section_stem_and_tokens(section)
    if bool(stem_tokens & {"preview", "excerpt", "teaser", "sample"}):
        return True
    title_norm, headings = _section_title_and_headings(section)
    return any(_PREVIEW_MARKER_RE.search(text) for text in (title_norm, *headings))


def _is_chapter_one_reset(section: DocumentSection) -> bool:
    title_norm, headings = _section_title_and_headings(section)
    return any(_CHAPTER_ONE_RESET_RE.search(text) for text in (title_norm, *headings))


def _is_promo_insert(section: DocumentSection, *, at_boundary: bool) -> bool:
    if (
        section.is_notes_only
        or is_cover_section(section)
        or is_part_divider(section)
        or _is_story_chapter(section)
        or _is_protected_editorial_front(section)
    ):
        return False

    text_blocks = _section_text_blocks(section)
    if len(text_blocks) > _PROMO_MAX_TEXT_BLOCKS:
        return False
    if sum(len(block.text) for block in text_blocks) > _PROMO_MAX_CHARS:
        return False

    stem, stem_tokens = _section_stem_and_tokens(section)
    title_norm, headings = _section_title_and_headings(section)
    all_text = " ".join([title_norm, *headings, *(b.text.casefold() for b in text_blocks)])

    has_promo_filename = _is_promo_filename(stem, stem_tokens)
    has_bare_domain = bool(_BARE_DOMAIN_RE.match(title_norm)) or (
        len(headings) == 1 and bool(_BARE_DOMAIN_RE.match(headings[0]))
    )
    has_url = bool(_URL_OR_DOMAIN_RE.search(all_text))
    has_strong_promo = bool(_STRONG_PROMO_RE.search(all_text))

    if at_boundary:
        has_boundary_cta = bool(_BOUNDARY_CTA_RE.search(all_text)) and (
            has_url or bool(_BOUNDARY_CTA_CONTEXT_RE.search(all_text))
        )
        return (
            has_promo_filename
            or has_bare_domain
            or has_strong_promo
            or has_url
            or has_boundary_cta
        )

    return has_promo_filename or (
        bool(_MID_BOOK_PUBLISHER_RE.search(all_text)) and (has_url or has_strong_promo)
    )


def _is_intrinsic_front_matter(
    section: DocumentSection,
    document: CanonicalDocument | None,
    first_pattern_story_order: int | None,
) -> bool:
    if section.is_notes_only or is_part_divider(section) or _is_story_chapter(section):
        return False

    title_norm, headings = _section_title_and_headings(section)
    stem, _ = _section_stem_and_tokens(section)
    if stem.startswith("wrap") or stem in _FRONT_MATTER_FILENAMES:
        return True

    if title_norm in _FRONT_MATTER_TITLES or any(h in _FRONT_MATTER_TITLES for h in headings):
        return True

    text_blocks = _section_text_blocks(section)
    if not text_blocks:
        return True

    combined_sample = " ".join([title_norm, *headings, *(b.text.casefold() for b in text_blocks[:5])])
    if any(marker in combined_sample for marker in _FRONT_MATTER_MARKERS):
        return True

    if document is not None and document.metadata.title:
        book_title = document.metadata.title.strip().casefold()
        if (title_norm == book_title or (headings and headings[0] == book_title)) and len(text_blocks) <= 2:
            return True

    if first_pattern_story_order is not None and section.order < first_pattern_story_order:
        if len(text_blocks) <= 2:
            return True
        if (
            not headings
            and len(text_blocks) <= 5
            and sum(len(block.text) for block in text_blocks) <= 600
        ):
            return True

    return False


def _is_intro_continuation(section: DocumentSection) -> bool:
    """Whether a section belongs to a contiguous intro block (cover/title/copyright/dedication/toc)."""
    if section.is_notes_only or is_part_divider(section) or _is_story_chapter(section):
        return False
    if (
        is_cover_section(section)
        or _is_explicit_title_page(section)
        or _is_explicit_preview_marker(section)
        or _is_copyright_section(section)
    ):
        return True
    stem, stem_tokens = _section_stem_and_tokens(section)
    if stem in _FRONT_MATTER_FILENAMES or bool(
        stem_tokens & {"dedication", "epigraph", "toc", "contents", "copyright", "title"}
    ):
        return True
    title_norm, headings = _section_title_and_headings(section)
    return title_norm in _FRONT_MATTER_TITLES or any(h in _FRONT_MATTER_TITLES for h in headings)


def _classify_document_sections(document: CanonicalDocument) -> dict[str, SectionRole]:
    ordered = document.ordered_sections
    if not ordered:
        return {}

    first_pattern_story_order = min(
        (s.order for s in ordered if _is_story_chapter(s)),
        default=None,
    )

    # Pass 1: Identify baseline story chapter candidates.
    story_indices: list[int] = []
    for idx, sec in enumerate(ordered):
        if sec.is_notes_only or is_part_divider(sec):
            continue
        if _is_story_chapter(sec):
            story_indices.append(idx)
            continue
        if is_cover_section(sec):
            continue
        if _is_intrinsic_front_matter(sec, document, first_pattern_story_order):
            continue
        if _is_back_matter_marker(sec):
            continue
        if _is_promo_insert(sec, at_boundary=False):
            continue
        story_indices.append(idx)

    # Peel boundary promo inserts from both ends of the baseline story list.
    while story_indices and not _is_story_chapter(ordered[story_indices[0]]) and _is_promo_insert(
        ordered[story_indices[0]], at_boundary=True
    ):
        story_indices.pop(0)
    while story_indices and not _is_story_chapter(ordered[story_indices[-1]]) and _is_promo_insert(
        ordered[story_indices[-1]], at_boundary=True
    ):
        story_indices.pop()

    story_set = set(story_indices)
    first_story_idx = story_indices[0] if story_indices else None

    # Pass 2: Detect PREVIEW_EXCERPT with omnibus, anthology and trailing-copyright protections.
    preview_start_idx: int | None = None
    if first_story_idx is not None:
        has_leading_copyright = any(
            _is_copyright_section(ordered[i]) for i in range(first_story_idx)
        )
        # Find internal new-book boundary clusters after first_story_idx.
        # Track clusters separated by story chapters so an anthology (>= 2 clusters) is protected.
        story_separated_clusters: list[int] = []
        last_cluster_in_gap: int | None = None
        i = first_story_idx + 1
        while i < len(ordered):
            if i in story_set:
                if last_cluster_in_gap is not None:
                    story_separated_clusters.append(last_cluster_in_gap)
                    last_cluster_in_gap = None
                i += 1
                continue

            sec = ordered[i]
            next_story_idx = next((idx for idx in story_indices if idx > i), None)
            next_story_is_ch1 = (
                next_story_idx is not None and _is_chapter_one_reset(ordered[next_story_idx])
            )
            next_is_intro = i + 1 < len(ordered) and _is_intro_continuation(ordered[i + 1])
            prev_is_back_or_promo = i > 0 and (
                _is_back_matter_marker(ordered[i - 1])
                or _is_promo_insert(ordered[i - 1], at_boundary=True)
            )

            is_boundary = False
            if not sec.is_notes_only and not is_part_divider(sec):
                if (
                    _is_explicit_cover(sec)
                    or _is_explicit_title_page(sec)
                    or _is_explicit_preview_marker(sec)
                    or (has_leading_copyright and _is_copyright_section(sec))
                ):
                    is_boundary = True
                elif is_cover_section(sec) and (
                    prev_is_back_or_promo or next_is_intro or next_story_is_ch1
                ):
                    is_boundary = True
                elif (
                    not _is_back_matter_marker(sec)
                    and not _is_promo_insert(sec, at_boundary=True)
                    and len(_section_text_blocks(sec)) <= 2
                    and _section_title_and_headings(sec)[1]
                    and (next_is_intro or next_story_is_ch1)
                ):
                    is_boundary = True

            if is_boundary:
                cluster_start = i
                i += 1
                while i < len(ordered) and i not in story_set and _is_intro_continuation(ordered[i]):
                    i += 1
                # Prefer the latest boundary cluster in the same non-story gap before following story
                # chapters (e.g., if HP1 trailing Copyright + Also By precedes HP2 Cover + HP2 Ch1).
                if next_story_idx is not None:
                    last_cluster_in_gap = cluster_start
                continue
            i += 1

        if (
            0 < len(story_separated_clusters) <= _PREVIEW_MAX_INTERNAL_CLUSTERS
        ):
            candidate_start = story_separated_clusters[-1]
            tail_story_indices = [idx for idx in story_indices if idx > candidate_start]
            tail_story_chapters = len(tail_story_indices)
            if _PREVIEW_MIN_CHAPTERS <= tail_story_chapters <= _PREVIEW_MAX_CHAPTERS:
                # Guard against continuously numbered multi-part books (e.g. Ch 1 -> Title 2 -> Ch 2).
                before_story_indices = [idx for idx in story_indices if idx < candidate_start]
                prev_num = (
                    _extract_chapter_number(ordered[before_story_indices[-1]])
                    if before_story_indices
                    else None
                )
                first_tail_num = _extract_chapter_number(ordered[tail_story_indices[0]])
                has_explicit_preview = any(
                    _is_explicit_preview_marker(ordered[idx])
                    for idx in range(candidate_start, tail_story_indices[0])
                )
                continues_numbering = (
                    prev_num is not None
                    and first_tail_num is not None
                    and first_tail_num > 1
                    and first_tail_num == prev_num + 1
                )
                if has_explicit_preview or not continues_numbering:
                    preview_start_idx = candidate_start

    # Pass 3: Determine main-book story indices and peel trailing boundary promos before preview.
    main_story_indices = [
        idx for idx in story_indices if preview_start_idx is None or idx < preview_start_idx
    ]
    while (
        main_story_indices
        and not _is_story_chapter(ordered[main_story_indices[-1]])
        and _is_promo_insert(ordered[main_story_indices[-1]], at_boundary=True)
    ):
        main_story_indices.pop()

    main_story_set = set(main_story_indices)
    first_main_story_idx = main_story_indices[0] if main_story_indices else None
    last_main_story_idx = main_story_indices[-1] if main_story_indices else None

    roles: dict[str, SectionRole] = {}
    for idx, sec in enumerate(ordered):
        if preview_start_idx is not None and idx >= preview_start_idx:
            roles[sec.id] = SectionRole.PREVIEW_EXCERPT
        elif sec.is_notes_only:
            roles[sec.id] = SectionRole.NOTES
        elif is_part_divider(sec):
            roles[sec.id] = SectionRole.PART_DIVIDER
        elif idx in main_story_set:
            roles[sec.id] = SectionRole.STORY_CHAPTER
        elif is_cover_section(sec):
            roles[sec.id] = SectionRole.COVER
        elif last_main_story_idx is not None and idx > last_main_story_idx:
            if _is_back_matter_marker(sec):
                roles[sec.id] = SectionRole.BACK_MATTER
            elif _is_promo_insert(sec, at_boundary=True):
                roles[sec.id] = SectionRole.PROMO_INSERT
            else:
                roles[sec.id] = SectionRole.BACK_MATTER
        elif first_main_story_idx is not None and idx < first_main_story_idx:
            if _is_promo_insert(sec, at_boundary=True):
                roles[sec.id] = SectionRole.PROMO_INSERT
            else:
                roles[sec.id] = SectionRole.FRONT_MATTER
        else:
            if _is_promo_insert(sec, at_boundary=False):
                roles[sec.id] = SectionRole.PROMO_INSERT
            else:
                roles[sec.id] = SectionRole.FRONT_MATTER
    return roles


def _standalone_section_role(section: DocumentSection) -> SectionRole:
    if section.is_notes_only:
        return SectionRole.NOTES
    if is_part_divider(section):
        return SectionRole.PART_DIVIDER
    if _is_story_chapter(section):
        return SectionRole.STORY_CHAPTER
    if is_cover_section(section):
        return SectionRole.COVER
    if _is_promo_insert(section, at_boundary=False):
        return SectionRole.PROMO_INSERT
    if _is_intrinsic_front_matter(section, None, None):
        return SectionRole.FRONT_MATTER
    if _is_back_matter_marker(section):
        return SectionRole.BACK_MATTER
    return SectionRole.STORY_CHAPTER


def _document_section_roles(document: CanonicalDocument) -> Mapping[str, SectionRole]:
    cached = getattr(document, "_section_roles_cache", None)
    if cached is not None:
        return cached
    roles = MappingProxyType(_classify_document_sections(document))
    if isinstance(document, CanonicalDocument):
        object.__setattr__(document, "_section_roles_cache", roles)
    return roles


def section_role(
    section: DocumentSection, document: CanonicalDocument | None = None
) -> SectionRole:
    """Classifies `section` into a semantic `SectionRole`."""
    if document is not None:
        roles = _document_section_roles(document)
        found = roles.get(section.id)
        if found is not None:
            return found
    return _standalone_section_role(section)


def is_non_story_section(
    section: DocumentSection, document: CanonicalDocument | None = None
) -> bool:
    """Whether `section` is outside main story chapters and notes pages."""
    return section_role(section, document) not in (
        SectionRole.STORY_CHAPTER,
        SectionRole.NOTES,
    )


def is_front_matter(
    section: DocumentSection, document: CanonicalDocument | None = None
) -> bool:
    """Identifies introductory front matter sections (cover, title page, TOC, part divider, leading promo).

    Preserves compatibility for leading promotional inserts placed before the first story chapter
    while excluding trailing back matter, trailing promos and preview excerpts.
    """
    if document is not None:
        roles = _document_section_roles(document)
        role = roles.get(section.id, _standalone_section_role(section))
        if role in (SectionRole.COVER, SectionRole.FRONT_MATTER, SectionRole.PART_DIVIDER):
            return True
        if role is SectionRole.PROMO_INSERT:
            first_story_order = min(
                (
                    s.order
                    for s in document.ordered_sections
                    if roles.get(s.id) is SectionRole.STORY_CHAPTER
                ),
                default=None,
            )
            return first_story_order is None or section.order < first_story_order
        return False

    role = _standalone_section_role(section)
    return role in (
        SectionRole.COVER,
        SectionRole.FRONT_MATTER,
        SectionRole.PART_DIVIDER,
        SectionRole.PROMO_INSERT,
    )


def is_cover_section(section: DocumentSection) -> bool:
    """Whether the section is a cover page rather than other front matter.

    A notes page is never a cover. Any other section is a cover when its filename
    stem is or starts with `cover`, its title or a heading is `cover`, or it
    holds an image and no text blocks.
    """
    if section.is_notes_only:
        return False

    filename = section.source_resource_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = filename.rsplit(".", 1)[0].casefold()
    if stem == "cover" or stem.startswith("cover"):
        return True

    title_norm = section.title.strip().casefold().strip("\"'«»")
    if title_norm == "cover":
        return True
    for block in section.blocks:
        if block.type is not BlockType.HEADING or not block.text.strip():
            continue
        if block.text.strip().casefold().strip("\"'«»") == "cover":
            return True

    has_image = False
    for block in section.blocks:
        if (block.type in _TEXT_BLOCK_TYPES or block.type is BlockType.HEADING) and block.text.strip():
            return False
        if block.type is BlockType.IMAGE:
            has_image = True
    return has_image


class ImportWarningKind(StrEnum):
    """Import warning kinds presented to the user in the interface."""

    DROPPED_BLOCK = "dropped_block"
    UNSUPPORTED_CONSTRUCT = "unsupported_construct"
    TOC_MISMATCH = "toc_mismatch"
    MISSING_RESOURCE = "missing_resource"
    OVERSIZED_BLOCK = "oversized_block"


@dataclass(frozen=True, slots=True)
class BookImportWarning:
    """Non-blocking import warning associated with a book, section, or block."""

    kind: ImportWarningKind
    message: str
    section_id: str | None = None
    block_id: str | None = None

    def __post_init__(self) -> None:
        if not self.message.strip():
            raise DocumentStructureError("текст предупреждения импорта пуст")


_UK_ENGLISH_REGIONS = frozenset({"gb", "uk", "au", "nz", "ie"})
_US_ENGLISH_REGIONS = frozenset({"us", "ca"})


def detect_english_variant(raw_language: str | None) -> Literal["uk", "us"] | None:
    """Detect UK or US English pronunciation variant from a BCP 47 language tag."""
    if not raw_language:
        return None
    normalized = raw_language.strip().replace("_", "-").casefold()
    if not normalized:
        return None
    parts = [part for part in normalized.split("-") if part]
    if not parts or parts[0] != "en":
        return None
    region: str | None = None
    for subtag in parts[1:]:
        if len(subtag) == 2 and subtag.isalpha():
            region = subtag
            break
    if region in _UK_ENGLISH_REGIONS:
        return "uk"
    if region in _US_ENGLISH_REGIONS:
        return "us"
    return None
