"""Unit tests for EPUB writer front-matter handling and recap behavior (P1.T1, AC-003, AC-004)."""

from pathlib import Path

from linguary.adapters.epub.writer import (
    EpubWriteRequest,
    _ExportWarnings,
    _OpaqueSource,
    _exported_sections,
    _render_chapters,
    _split_leading_front_matter,
)
from linguary.application.layout.book import BookLayout
from linguary.application.layout.legend import LayoutFeatures
from linguary.domain.document import (
    BlockType,
    BookMetadata,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    ImportWarningKind,
    SourceReference,
    has_meaningful_part_title,
    is_cover_section,
    is_front_matter,
    is_part_divider,
)
from linguary.web.labels import IMPORT_WARNING_LABELS


def _block(section_id: str, block_id: str, text: str, block_type: BlockType = BlockType.PARAGRAPH, order: int = 0) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id=section_id,
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference(resource_path="chapter.xhtml", structural_path="/p[1]"),
    )


def test_front_matter_classification_in_domain() -> None:
    """Sections before first story chapter or matching front-matter patterns are classified as front matter."""
    title_section = DocumentSection(
        id="sec-title",
        document_id="book-1",
        title="Title Page",
        order=0,
        source_resource_path="title.xhtml",
        blocks=(_block("sec-title", "b1", "Pride and Prejudice", BlockType.HEADING, 0),),
    )
    toc_section = DocumentSection(
        id="sec-toc",
        document_id="book-1",
        title="Table of Contents",
        order=1,
        source_resource_path="toc.xhtml",
        blocks=(_block("sec-toc", "b2", "Contents", BlockType.HEADING, 0),),
    )
    dedication_section = DocumentSection(
        id="sec-dedication",
        document_id="book-1",
        title="Dedication",
        order=2,
        source_resource_path="dedication.xhtml",
        blocks=(_block("sec-dedication", "b3", "For my friends.", BlockType.PARAGRAPH, 0),),
    )
    ch1_section = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1",
        order=3,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "b4", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "b5", "It is a truth universally acknowledged...", BlockType.PARAGRAPH, 1),
        ),
    )
    ch2_section = DocumentSection(
        id="sec-ch2",
        document_id="book-1",
        title="Chapter 2",
        order=4,
        source_resource_path="ch2.xhtml",
        blocks=(
            _block("sec-ch2", "b6", "Chapter 2", BlockType.HEADING, 0),
            _block("sec-ch2", "b7", "Mr. Bennet was among the earliest of those...", BlockType.PARAGRAPH, 1),
        ),
    )

    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Pride and Prejudice"),
        source_language="en",
        target_language="ru",
        sections=(title_section, toc_section, dedication_section, ch1_section, ch2_section),
    )

    assert is_front_matter(title_section, doc) is True
    assert doc.is_front_matter(title_section) is True

    assert is_front_matter(toc_section, doc) is True
    assert doc.is_front_matter(toc_section) is True

    assert is_front_matter(dedication_section, doc) is True
    assert doc.is_front_matter(dedication_section) is True

    assert is_front_matter(ch1_section, doc) is False
    assert doc.is_front_matter(ch1_section) is False

    assert is_front_matter(ch2_section, doc) is False
    assert doc.is_front_matter(ch2_section) is False


def test_is_cover_section_distinguishes_cover_from_other_front_matter() -> None:
    """A cover is recognized by filename, title, heading, or a textless image, not by front matter alone."""

    def _section(
        section_id: str,
        order: int,
        title: str,
        path: str,
        blocks: tuple[DocumentBlock, ...],
    ) -> DocumentSection:
        return DocumentSection(
            id=section_id,
            document_id="book-1",
            title=title,
            order=order,
            source_resource_path=path,
            blocks=blocks,
        )

    def _paragraph(section_id: str, block_id: str, text: str, order: int = 0) -> DocumentBlock:
        return _block(section_id, block_id, text, order=order)

    cover_xhtml = _section(
        "sec-cover-xhtml",
        0,
        "Front",
        "OEBPS/cover.xhtml",
        (_paragraph("sec-cover-xhtml", "cover-xhtml-p", "The book opens on this page."),),
    )
    cover_html = _section(
        "sec-cover-html",
        1,
        "Front",
        "OEBPS/Cover.html",
        (_paragraph("sec-cover-html", "cover-html-p", "The book opens on this page."),),
    )
    cover_page = _section(
        "sec-cover-page",
        2,
        "Front",
        "text/cover-page.xhtml",
        (_paragraph("sec-cover-page", "cover-page-p", "The book opens on this page."),),
    )
    cover_page_underscore = _section(
        "sec-cover-underscore",
        3,
        "Front",
        "text/cover_page.xhtml",
        (_paragraph("sec-cover-underscore", "cover-underscore-p", "The book opens on this page."),),
    )
    titled_cover = _section(
        "sec-titled-cover",
        4,
        "«Cover»",
        "frontispiece.xhtml",
        (_paragraph("sec-titled-cover", "titled-cover-p", "A line under the cover title."),),
    )
    heading_cover = _section(
        "sec-heading-cover",
        5,
        "Opening",
        "opening.xhtml",
        (
            _block("sec-heading-cover", "heading-cover-h", "Cover", BlockType.HEADING, 0),
            _paragraph("sec-heading-cover", "heading-cover-p", "A line under the heading.", 1),
        ),
    )
    image_cover = _section(
        "sec-image-cover",
        6,
        "Plate",
        "plate.xhtml",
        (_block("sec-image-cover", "image-cover-i", "A purple cloak.", BlockType.IMAGE, 0),),
    )
    title_page = _section(
        "sec-title",
        7,
        "Title Page",
        "title.xhtml",
        (_block("sec-title", "title-h", "The Great Novel", BlockType.HEADING, 0),),
    )
    promo_texts = (
        "Readers can find extra notes on Pottermore.",
        "The site lists maps and character sketches.",
        "Visit Pottermore after you finish the chapter.",
    )
    promo = _section(
        "sec-promo",
        8,
        "Pottermore",
        "pottermore.xhtml",
        tuple(
            _paragraph("sec-promo", f"promo-{index}", text, index)
            for index, text in enumerate(promo_texts)
        ),
    )
    chapter = _section(
        "sec-ch1",
        9,
        "Chapter 1",
        "chapter-1.xhtml",
        (
            _block("sec-ch1", "ch1-i", "A street at evening.", BlockType.IMAGE, 0),
            _block("sec-ch1", "ch1-h", "Chapter 1", BlockType.HEADING, 1),
            _paragraph("sec-ch1", "ch1-p", "The tale starts on this page.", 2),
        ),
    )
    notes = _section(
        "sec-notes",
        10,
        "Cover",
        "notes/cover.xhtml",
        (
            _block("sec-notes", "notes-h", "Cover", BlockType.HEADING, 0),
            _block("sec-notes", "notes-f", "A note about the cloak.", BlockType.FOOTNOTE, 1),
        ),
    )
    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="A Magical Story"),
        source_language="en",
        target_language="ru",
        sections=(
            cover_xhtml,
            cover_html,
            cover_page,
            cover_page_underscore,
            titled_cover,
            heading_cover,
            image_cover,
            title_page,
            promo,
            chapter,
            notes,
        ),
    )

    def _expect_cover(section: DocumentSection, expected: bool) -> None:
        assert is_cover_section(section) is expected
        assert doc.is_cover_section(section) is expected

    assert is_front_matter(cover_xhtml, doc) is True
    for section in (cover_xhtml, cover_html, cover_page, cover_page_underscore):
        _expect_cover(section, True)
    _expect_cover(titled_cover, True)
    _expect_cover(heading_cover, True)
    _expect_cover(image_cover, True)

    assert is_front_matter(title_page, doc) is True
    _expect_cover(title_page, False)
    assert is_front_matter(promo, doc) is True
    _expect_cover(promo, False)
    assert is_front_matter(chapter, doc) is False
    _expect_cover(chapter, False)
    assert notes.is_notes_only is True
    _expect_cover(notes, False)


def test_short_headingless_promo_section_before_first_story_chapter_is_front_matter() -> None:
    """A headingless insert of at most five text blocks and 600 characters before the first story chapter is front matter."""
    promo_texts = (
        "Readers can find extra notes on the companion site.",
        "The site lists maps and character sketches.",
        "Visit the companion site after you finish.",
    )
    assert 2 < len(promo_texts) <= 5
    assert sum(len(text) for text in promo_texts) <= 600
    promo_section = DocumentSection(
        id="sec-promo",
        document_id="book-1",
        title="Companion site",
        order=0,
        source_resource_path="companion.xhtml",
        blocks=tuple(
            _block("sec-promo", f"promo-{index}", text, order=index)
            for index, text in enumerate(promo_texts)
        ),
    )
    boundary_texts = ("n" * 120,) * 5
    assert len(boundary_texts) == 5
    assert sum(len(text) for text in boundary_texts) == 600
    boundary_section = DocumentSection(
        id="sec-boundary",
        document_id="book-1",
        title="Opening note",
        order=0,
        source_resource_path="opening-note.xhtml",
        blocks=tuple(
            _block("sec-boundary", f"bound-{index}", text, order=index)
            for index, text in enumerate(boundary_texts)
        ),
    )
    chapter_section = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "ch1-h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "ch1-p", "The tale starts on this page.", order=1),
        ),
    )

    promo_doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Synthetic Reader"),
        source_language="en",
        target_language="ru",
        sections=(promo_section, chapter_section),
    )
    boundary_doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Synthetic Reader"),
        source_language="en",
        target_language="ru",
        sections=(boundary_section, chapter_section),
    )

    assert is_front_matter(promo_section, promo_doc) is True
    assert promo_doc.is_front_matter(promo_section) is True
    assert is_front_matter(chapter_section, promo_doc) is False
    assert is_front_matter(boundary_section, boundary_doc) is True
    assert boundary_doc.is_front_matter(boundary_section) is True


def test_custom_named_story_chapter_before_pattern_chapter_is_not_front_matter() -> None:
    """A chapter with a custom name and more than 2 paragraphs before Chapter 2 is not front matter."""
    ch1_section = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="The Boy Who Lived",
        order=0,
        source_resource_path="story1.xhtml",
        blocks=(
            _block("sec-ch1", "b1", "The Boy Who Lived", BlockType.HEADING, 0),
            _block("sec-ch1", "b2", "Mr. and Mrs. Dursley were proud to say...", BlockType.PARAGRAPH, 1),
            _block("sec-ch1", "b3", "They were the last people you'd expect...", BlockType.PARAGRAPH, 2),
            _block("sec-ch1", "b4", "Mr. Dursley was the director of a firm...", BlockType.PARAGRAPH, 3),
        ),
    )
    ch2_section = DocumentSection(
        id="sec-ch2",
        document_id="book-1",
        title="Chapter 2: The Vanishing Glass",
        order=1,
        source_resource_path="story2.xhtml",
        blocks=(
            _block("sec-ch2", "b5", "Chapter 2", BlockType.HEADING, 0),
            _block("sec-ch2", "b6", "Nearly ten years had passed.", BlockType.PARAGRAPH, 1),
        ),
    )
    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="A Magical Story"),
        source_language="en",
        target_language="ru",
        sections=(ch1_section, ch2_section),
    )
    assert is_front_matter(ch1_section, doc) is False
    assert doc.is_front_matter(ch1_section) is False
    assert is_front_matter(ch2_section, doc) is False
    assert doc.is_front_matter(ch2_section) is False


def test_long_headingless_prologue_before_first_story_chapter_is_not_front_matter() -> None:
    """Headingless text before the first numbered chapter stays content when it exceeds five blocks or 600 characters.

    The section title must not match a story-chapter pattern: a titled prologue would be excluded earlier, and this test would not pin the length bound.
    """
    over_length_texts = ("x" * 121,) + ("x" * 120,) * 4
    assert len(over_length_texts) == 5
    assert sum(len(text) for text in over_length_texts) == 601
    over_length_section = DocumentSection(
        id="sec-long",
        document_id="book-1",
        title="Opening lines",
        order=0,
        source_resource_path="opening-lines.xhtml",
        blocks=tuple(
            _block("sec-long", f"long-{index}", text, order=index)
            for index, text in enumerate(over_length_texts)
        ),
    )
    over_count_texts = ("Short line.",) * 6
    assert len(over_count_texts) == 6
    assert sum(len(text) for text in over_count_texts) <= 600
    over_count_section = DocumentSection(
        id="sec-many",
        document_id="book-1",
        title="Opening lines",
        order=0,
        source_resource_path="opening-lines.xhtml",
        blocks=tuple(
            _block("sec-many", f"many-{index}", text, order=index)
            for index, text in enumerate(over_count_texts)
        ),
    )
    chapter_section = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "ch1-h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "ch1-p", "The tale starts on this page.", order=1),
        ),
    )

    def _document(intro: DocumentSection) -> CanonicalDocument:
        return CanonicalDocument(
            id="book-1",
            metadata=BookMetadata(title="Synthetic Reader"),
            source_language="en",
            target_language="ru",
            sections=(intro, chapter_section),
        )

    over_length_doc = _document(over_length_section)
    over_count_doc = _document(over_count_section)
    assert is_front_matter(over_length_section, over_length_doc) is False
    assert over_length_doc.is_front_matter(over_length_section) is False
    assert is_front_matter(over_count_section, over_count_doc) is False
    assert over_count_doc.is_front_matter(over_count_section) is False
    assert is_front_matter(chapter_section, over_length_doc) is False


def test_first_story_chapter_does_not_recap_front_matter() -> None:
    """The first story chapter following front matter does not receive a 'Previously' recap from front matter."""
    title_section = DocumentSection(
        id="sec-title",
        document_id="book-1",
        title="Title Page",
        order=0,
        source_resource_path="title.xhtml",
        blocks=(_block("sec-title", "b1", "The Great Novel", BlockType.HEADING, 0),),
    )
    ch1_section = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "b2", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "b3", "Story begins here.", BlockType.PARAGRAPH, 1),
        ),
    )
    ch2_section = DocumentSection(
        id="sec-ch2",
        document_id="book-1",
        title="Chapter 2",
        order=2,
        source_resource_path="ch2.xhtml",
        blocks=(
            _block("sec-ch2", "b4", "Chapter 2", BlockType.HEADING, 0),
            _block("sec-ch2", "b5", "Story continues here.", BlockType.PARAGRAPH, 1),
        ),
    )

    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="The Great Novel"),
        source_language="en",
        target_language="ru",
        sections=(title_section, ch1_section, ch2_section),
    )

    request = EpubWriteRequest(document=doc, target_path="output.epub")
    opaque = _OpaqueSource(source_path=None)
    warnings = _ExportWarnings()

    from lxml import etree

    chapters = _render_chapters(request, opaque=opaque, warnings=warnings)
    assert len(chapters) == 3

    # Title section has no previously
    title_content = etree.tostring(chapters[0].root)
    assert b"linguary-previously" not in title_content

    # Chapter 1 is story chapter following front matter, must not have previously
    ch1_content = etree.tostring(chapters[1].root)
    assert b"linguary-previously" not in ch1_content

    # If title had a summary, ch1 would still have previous=None
    assert chapters[0].section_id == "sec-title"
    assert chapters[1].section_id == "sec-ch1"
    assert chapters[2].section_id == "sec-ch2"


def test_part_divider_classification_and_export_preservation() -> None:
    """Standalone part dividers are skipped as non-story sections, kept in learner export, and stay after the legend."""
    cover = DocumentSection(
        id="sec-cover",
        document_id="book-1",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(_block("sec-cover", "b-cov", "", BlockType.IMAGE, 0),),
    )
    dedication = DocumentSection(
        id="sec-ded",
        document_id="book-1",
        title="Dedication",
        order=1,
        source_resource_path="dedication.xhtml",
        blocks=(_block("sec-ded", "b-ded", "For my aunt.", BlockType.PARAGRAPH, 0),),
    )
    toc_section = DocumentSection(
        id="sec-toc",
        document_id="book-1",
        title="Contents",
        order=2,
        source_resource_path="toc.xhtml",
        blocks=(
            _block("sec-toc", "b-toc-h", "Contents", BlockType.HEADING, 0),
            _block("sec-toc", "b-toc-p", "Chapter 1", BlockType.PARAGRAPH, 1),
        ),
    )
    promo_section = DocumentSection(
        id="sec-promo",
        document_id="book-1",
        title="Also by the Author",
        order=3,
        source_resource_path="also_by.xhtml",
        blocks=(_block("sec-promo", "b-promo", "Also by Neal Shusterman", BlockType.PARAGRAPH, 0),),
    )
    part1_heading_divider = DocumentSection(
        id="sec-part1",
        document_id="book-1",
        title="Part One: Afterlights",
        order=4,
        source_resource_path="part1.xhtml",
        blocks=(
            _block("sec-part1", "b-p1h1", "PART ONE", BlockType.HEADING, 0),
            _block("sec-part1", "b-p1h2", "Afterlights", BlockType.HEADING, 1),
        ),
    )
    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1",
        order=5,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "b-c1h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "b-c1p", "Story begins here.", BlockType.PARAGRAPH, 1),
        ),
    )
    part2_paragraph_divider = DocumentSection(
        id="sec-part2",
        document_id="book-1",
        title="PART TWO Mary, Queen of Snots",
        order=6,
        source_resource_path="ch1-7.xhtml",
        blocks=(
            _block("sec-part2", "b-p2a", "PART TWO", BlockType.PARAGRAPH, 0),
            _block("sec-part2", "b-p2b", "Mary, Queen of Snots", BlockType.PARAGRAPH, 1),
        ),
    )
    book_story_chapter = DocumentSection(
        id="sec-book1",
        document_id="book-1",
        title="Book 1",
        order=7,
        source_resource_path="book1.xhtml",
        blocks=(
            _block("sec-book1", "b-bk1h", "Book 1", BlockType.HEADING, 0),
            _block("sec-book1", "b-bk1p", "A real chapter titled Book 1.", BlockType.PARAGRAPH, 1),
        ),
    )
    combined_part_and_chapter = DocumentSection(
        id="sec-combined",
        document_id="book-1",
        title="PART ONE Afterlights",
        order=8,
        source_resource_path="ch1-2.xhtml",
        blocks=(
            _block("sec-combined", "b-cmb1", "PART ONE", BlockType.PARAGRAPH, 0),
            _block("sec-combined", "b-cmb2", "CHAPTER 1", BlockType.PARAGRAPH, 1),
            _block("sec-combined", "b-cmb3", "On a hairpin turn, a car crashed.", BlockType.PARAGRAPH, 2),
        ),
    )

    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Everlost"),
        source_language="en",
        target_language="ru",
        sections=(
            cover,
            dedication,
            toc_section,
            promo_section,
            part1_heading_divider,
            ch1,
            part2_paragraph_divider,
            book_story_chapter,
            combined_part_and_chapter,
        ),
    )

    assert is_part_divider(part1_heading_divider) is True
    assert doc.is_front_matter(part1_heading_divider) is True
    assert is_part_divider(part2_paragraph_divider) is True
    assert doc.is_front_matter(part2_paragraph_divider) is True

    assert is_part_divider(cover) is False
    assert is_part_divider(ch1) is False
    assert is_part_divider(book_story_chapter) is False
    assert doc.is_front_matter(book_story_chapter) is False
    assert is_part_divider(combined_part_and_chapter) is False
    assert doc.is_front_matter(combined_part_and_chapter) is False

    request = EpubWriteRequest(
        document=doc,
        target_path="output.epub",
        layout=BookLayout(
            chapters={},
            legend=(),
            ipa_key=(),
            who_is_who=(),
            features=LayoutFeatures(
                has_translation=False,
                has_notes=False,
                labels=frozenset(),
                has_ipa=False,
                has_poems=False,
                has_speakers=False,
                sections=frozenset(),
            ),
        ),
    )
    exported_ids = [section.id for section in _exported_sections(request)]
    assert exported_ids == [
        "sec-cover",
        "sec-ded",
        "sec-part1",
        "sec-ch1",
        "sec-part2",
        "sec-book1",
        "sec-combined",
    ]

    chapters = _render_chapters(
        request, opaque=_OpaqueSource(source_path=None), warnings=_ExportWarnings()
    )
    leading, rest = _split_leading_front_matter(chapters, request)
    assert [c.section_id for c in leading] == ["sec-cover", "sec-ded"]
    assert [c.section_id for c in rest] == [
        "sec-part1",
        "sec-ch1",
        "sec-part2",
        "sec-book1",
        "sec-combined",
    ]


def test_dropped_front_matter_protects_editorial_pages_with_urls_or_shop_words() -> None:
    """B-1 regression: editorial title/dedication/copyright stay exported while promo pages drop."""
    from linguary.adapters.epub.writer import _is_dropped_front_matter

    def _sec(
        sid: str, title: str, resource: str, order: int, paras: tuple[str, ...], *, heading: str | None = None
    ) -> DocumentSection:
        blocks = []
        idx = 0
        if heading is not None:
            blocks.append(
                DocumentBlock.create(
                    document_id="doc-fm",
                    section_id=sid,
                    type=BlockType.HEADING,
                    order=idx,
                    text=heading,
                    source_reference=SourceReference(resource, "/html/body/h1[1]"),
                )
            )
            idx += 1
        for p_idx, text in enumerate(paras, start=1):
            blocks.append(
                DocumentBlock.create(
                    document_id="doc-fm",
                    section_id=sid,
                    type=BlockType.PARAGRAPH,
                    order=idx,
                    text=text,
                    source_reference=SourceReference(resource, f"/html/body/p[{p_idx}]"),
                )
            )
            idx += 1
        return DocumentSection(sid, "doc-fm", title, order, resource, tuple(blocks))

    title_shop = _sec(
        "s1", "The Old Curiosity Shop", "title.xhtml", 0, ("Charles Dickens",), heading="The Old Curiosity Shop"
    )
    ded_shop = _sec(
        "s2", "Dedication", "dedication.xhtml", 1, ("For my sister, who spent the summer in a bookshop.",)
    )
    copy_4th = _sec(
        "s3",
        "Copyright",
        "copyright.xhtml",
        2,
        (
            "Bloomsbury Publishing Plc",
            "50 Bedford Square, London",
            "www.bloomsbury.com",
            "Copyright 1997 Author. ISBN 978-0-00-000000-0.",
        ),
    )
    copy_symbol = _sec(
        "s4", "Info", "info.xhtml", 3, ("© 1997 Author. Published at bloomsbury.com.",)
    )
    title_url = _sec(
        "s5", "Title Page", "title.xhtml", 4, ("Some Novel", "Bloomsbury Publishing", "www.bloomsbury.com")
    )
    promo_domain = _sec(
        "s6",
        "Pottermore.com",
        "hp01_experience_en-gb.html",
        5,
        ("Visit pottermore.com for more adventures.",),
    )
    promo_shop = _sec(
        "s7",
        "The Pottermore Shop",
        "hp02_pottermore_en-gb.html",
        6,
        ("Discover exclusive editions at pottermore.com.",),
    )
    preface_visit = _sec(
        "s7b",
        "A Visit to the Archive",
        "preface.xhtml",
        7,
        ("Discover the past through old letters and notebooks.",),
        heading="A Visit to the Archive",
    )
    chapter = _sec(
        "s8",
        "Chapter 1",
        "ch01.xhtml",
        8,
        ("Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that they were perfectly normal. " * 6,),
        heading="Chapter 1",
    )
    doc = CanonicalDocument(
        id="doc-fm",
        metadata=BookMetadata(title="Test"),
        source_language="en",
        target_language="ru",
        sections=(
            title_shop,
            ded_shop,
            copy_4th,
            copy_symbol,
            title_url,
            promo_domain,
            promo_shop,
            preface_visit,
            chapter,
        ),
    )
    for kept in (title_shop, ded_shop, copy_4th, copy_symbol, title_url, preface_visit):
        assert _is_dropped_front_matter(kept, doc) is False, f"unexpectedly dropped {kept.id}"
    for dropped in (promo_domain, promo_shop):
        assert _is_dropped_front_matter(dropped, doc) is True, f"expected drop for {dropped.id}"


def test_has_meaningful_part_title_distinguishes_titled_and_bare_dividers() -> None:
    """Part dividers with real subtitles are distinguished from bare numbered dividers while staying front matter."""
    titled_heading = DocumentSection(
        id="sec-part1-titled",
        document_id="book-1",
        title="PART ONE / Afterlights",
        order=0,
        source_resource_path="part1.xhtml",
        blocks=(
            _block("sec-part1-titled", "b-p1t-1", "PART ONE", BlockType.HEADING, 0),
            _block("sec-part1-titled", "b-p1t-2", "Afterlights", BlockType.HEADING, 1),
        ),
    )
    titled_paragraphs = DocumentSection(
        id="sec-part2-titled",
        document_id="book-1",
        title="PART TWO / Mary, Queen of Snots",
        order=1,
        source_resource_path="part2.xhtml",
        blocks=(
            _block("sec-part2-titled", "b-p2t-1", "PART TWO", BlockType.PARAGRAPH, 0),
            _block("sec-part2-titled", "b-p2t-2", "Mary, Queen of Snots", BlockType.PARAGRAPH, 1),
        ),
    )
    subtitle_in_block_only = DocumentSection(
        id="sec-part3-block-title",
        document_id="book-1",
        title="Part Three",
        order=2,
        source_resource_path="part3.xhtml",
        blocks=(
            _block("sec-part3-block-title", "b-p3t-1", "PART THREE", BlockType.PARAGRAPH, 0),
            _block("sec-part3-block-title", "b-p3t-2", "The Chocolate Ogre", BlockType.PARAGRAPH, 1),
        ),
    )
    bare_part_one = DocumentSection(
        id="sec-bare-part-one",
        document_id="book-1",
        title="PART ONE",
        order=3,
        source_resource_path="bare1.xhtml",
        blocks=(_block("sec-bare-part-one", "b-bp1", "PART ONE", BlockType.HEADING, 0),),
    )
    bare_part_two = DocumentSection(
        id="sec-bare-part-two",
        document_id="book-1",
        title="Part 2 —",
        order=4,
        source_resource_path="bare2.xhtml",
        blocks=(
            _block("sec-bare-part-two", "b-bp2a", "Part 2", BlockType.PARAGRAPH, 0),
            _block("sec-bare-part-two", "b-bp2b", "— 2024 —", BlockType.PARAGRAPH, 1),
        ),
    )
    bare_book_iv = DocumentSection(
        id="sec-bare-book-iv",
        document_id="book-1",
        title="Book IV",
        order=5,
        source_resource_path="bare3.xhtml",
        blocks=(_block("sec-bare-book-iv", "b-biv", "Book IV.", BlockType.HEADING, 0),),
    )
    bare_ru_part = DocumentSection(
        id="sec-bare-ru",
        document_id="book-1",
        title="Часть вторая",
        order=6,
        source_resource_path="bare4.xhtml",
        blocks=(_block("sec-bare-ru", "b-bru", "Часть вторая.", BlockType.HEADING, 0),),
    )
    regular_chapter = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1: Afterlights",
        order=7,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "b-ch1h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "b-ch1p", "Nick and Allie woke up in the woods.", BlockType.PARAGRAPH, 1),
        ),
    )
    dedication = DocumentSection(
        id="sec-ded",
        document_id="book-1",
        title="Dedication",
        order=8,
        source_resource_path="dedication.xhtml",
        blocks=(_block("sec-ded", "b-ded", "For everyone.", BlockType.PARAGRAPH, 0),),
    )

    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Everlost"),
        source_language="en",
        target_language="ru",
        sections=(
            titled_heading,
            titled_paragraphs,
            subtitle_in_block_only,
            bare_part_one,
            bare_part_two,
            bare_book_iv,
            bare_ru_part,
            regular_chapter,
            dedication,
        ),
    )

    for section in (titled_heading, titled_paragraphs, subtitle_in_block_only):
        assert is_part_divider(section) is True
        assert is_front_matter(section, doc) is True
        assert doc.is_front_matter(section) is True
        assert has_meaningful_part_title(section) is True
        assert doc.has_meaningful_part_title(section) is True

    for section in (bare_part_one, bare_part_two, bare_book_iv, bare_ru_part):
        assert is_part_divider(section) is True
        assert is_front_matter(section, doc) is True
        assert doc.is_front_matter(section) is True
        assert has_meaningful_part_title(section) is False
        assert doc.has_meaningful_part_title(section) is False

    for section in (regular_chapter, dedication):
        assert is_part_divider(section) is False
        assert has_meaningful_part_title(section) is False
        assert doc.has_meaningful_part_title(section) is False


def test_every_import_warning_kind_has_ui_label() -> None:
    """Every `ImportWarningKind` enum value is mapped to a Russian label."""
    assert set(IMPORT_WARNING_LABELS) == set(ImportWarningKind)


def test_meaningful_part_divider_renders_layout_help_without_chapter_front_or_renumbering() -> None:
    """Meaningful part dividers render layout hints/translations while keeping frontmatter semantics."""
    from lxml import etree

    from linguary.adapters.epub.writer import _ChapterRenderer, _EPUB_NAMESPACE, _XHTML_NAMESPACE
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.domain import (
        BeforeYouReadEntry,
        BlockProcessingResult,
        BlockTreatment,
        GlossaryHint,
        LearningMaterial,
    )

    cover = DocumentSection(
        id="sec-cover",
        document_id="book-1",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(_block("sec-cover", "b-cov", "Everlost Cover", BlockType.PARAGRAPH, 0),),
    )
    title_page = DocumentSection(
        id="sec-title",
        document_id="book-1",
        title="Title Page",
        order=1,
        source_resource_path="title.xhtml",
        blocks=(_block("sec-title", "b-title", "Everlost", BlockType.HEADING, 0),),
    )
    part1_titled = DocumentSection(
        id="sec-part1",
        document_id="book-1",
        title="PART ONE / Afterlights",
        order=2,
        source_resource_path="part1.xhtml",
        blocks=(
            _block("sec-part1", "b-p1-num", "PART ONE", BlockType.HEADING, 0),
            _block("sec-part1", "b-p1-sub", "Afterlights", BlockType.HEADING, 1),
        ),
    )
    bare_part = DocumentSection(
        id="sec-part-bare",
        document_id="book-1",
        title="PART TWO",
        order=3,
        source_resource_path="part2-bare.xhtml",
        blocks=(_block("sec-part-bare", "b-pb-num", "PART TWO", BlockType.HEADING, 0),),
    )
    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="book-1",
        title="Chapter 1",
        order=4,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "b-c1-h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "b-c1-p", "Nick woke up in a dark forest.", BlockType.PARAGRAPH, 1),
        ),
    )
    part3_translated = DocumentSection(
        id="sec-part3",
        document_id="book-1",
        title="PART THREE / The Land of Lost Things",
        order=5,
        source_resource_path="part3.xhtml",
        blocks=(
            _block("sec-part3", "b-p3-num", "PART THREE", BlockType.HEADING, 0),
            _block("sec-part3", "b-p3-sub", "The Land of Lost Things", BlockType.HEADING, 1),
        ),
    )

    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Everlost"),
        source_language="en",
        target_language="ru",
        sections=(cover, title_page, part1_titled, bare_part, ch1, part3_translated),
    )

    results = {
        "b-cov": BlockProcessingResult(
            block_id="b-cov",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Обложка Эверлоста",
            glossary_hints=(GlossaryHint("Cover", "обложка", ""),),
        ),
        "b-title": BlockProcessingResult(
            block_id="b-title",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Эверлост",
            glossary_hints=(GlossaryHint("Everlost", "Эверлост", ""),),
        ),
        "b-p1-num": BlockProcessingResult(
            block_id="b-p1-num",
            treatment=BlockTreatment.READ_AS_IS,
        ),
        "b-p1-sub": BlockProcessingResult(
            block_id="b-p1-sub",
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Afterlights", "послесветы", "Дети, застрявшие между мирами."),),
        ),
        "b-pb-num": BlockProcessingResult(
            block_id="b-pb-num",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="ЧАСТЬ ВТОРАЯ",
            glossary_hints=(GlossaryHint("PART TWO", "часть вторая", ""),),
        ),
        "b-c1-p": BlockProcessingResult(
            block_id="b-c1-p",
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("woke up", "проснулся", ""),),
        ),
        "b-p3-num": BlockProcessingResult(
            block_id="b-p3-num",
            treatment=BlockTreatment.READ_AS_IS,
        ),
        "b-p3-sub": BlockProcessingResult(
            block_id="b-p3-sub",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Страна потерянных вещей",
        ),
    }

    layout = build_book_layout(
        LayoutInputs(
            document=doc,
            results=results,
            analyses=(),
            concepts=(),
            reader_level="a2",
        )
    )
    learning_materials = {
        "sec-part1": LearningMaterial(
            section_id="sec-part1",
            chapter_summary="Part one summary that must not become a recap.",
            before_you_read=(BeforeYouReadEntry("Afterlights", "Should not render on divider."),),
        ),
        "sec-ch1": LearningMaterial(
            section_id="sec-ch1",
            chapter_summary="Nick wakes up in the forest.",
            before_you_read=(),
        ),
        "sec-part3": LearningMaterial(
            section_id="sec-part3",
            chapter_summary="",
            before_you_read=(BeforeYouReadEntry("Lost Things", "Should not render on divider."),),
        ),
    }

    request = EpubWriteRequest(
        document=doc,
        target_path="output.epub",
        layout=layout,
        learning_materials=learning_materials,
    )
    opaque = _OpaqueSource(source_path=None)
    warnings = _ExportWarnings()

    chapters = {
        chapter.section_id: chapter
        for chapter in _render_chapters(request, opaque=opaque, warnings=warnings)
    }

    ns = {"x": _XHTML_NAMESPACE, "epub": _EPUB_NAMESPACE}

    # 1. Meaningful part divider with glossary_hints ("PART ONE / Afterlights").
    part1_root = chapters["sec-part1"].root
    part1_section = part1_root.xpath(".//x:section", namespaces=ns)[0]
    assert part1_section.get(f"{{{_EPUB_NAMESPACE}}}type") == "frontmatter"
    part1_html = etree.tostring(part1_root, encoding="unicode")
    assert "linguary-previously" not in part1_html
    assert "linguary-before-you-read" not in part1_html
    assert "lg-front" not in part1_html

    part1_units = part1_section.xpath("./x:div[contains(@class, 'lg-unit')]", namespaces=ns)
    assert len(part1_units) == 2
    # "PART ONE" stays pure source without translation or notes.
    assert "PART ONE" in "".join(part1_units[0].itertext())
    assert part1_units[0].xpath(".//x:p[@class='lg-tr']", namespaces=ns) == []
    assert part1_units[0].xpath(".//x:ol[@class='lg-notes']", namespaces=ns) == []
    # "Afterlights" renders its glossary hint and marker link.
    assert "Afterlights" in "".join(part1_units[1].itertext())
    notes = part1_units[1].xpath(".//x:ol[@class='lg-notes']/x:li", namespaces=ns)
    assert len(notes) == 1
    assert notes[0].get("id") == "lg-n1"
    assert "Afterlights" in "".join(notes[0].itertext())
    assert "послесветы" in "".join(notes[0].itertext())
    marker = part1_units[1].xpath(".//x:a[@class='lg-ref']", namespaces=ns)
    assert len(marker) == 1
    assert marker[0].get("href") == "#lg-n1"

    # 2. Meaningful part divider with translation ("PART THREE / The Land of Lost Things").
    part3_root = chapters["sec-part3"].root
    part3_section = part3_root.xpath(".//x:section", namespaces=ns)[0]
    assert part3_section.get(f"{{{_EPUB_NAMESPACE}}}type") == "frontmatter"
    part3_html = etree.tostring(part3_root, encoding="unicode")
    assert "linguary-previously" not in part3_html
    assert "linguary-before-you-read" not in part3_html
    part3_units = part3_section.xpath("./x:div[contains(@class, 'lg-unit')]", namespaces=ns)
    assert len(part3_units) == 2
    assert part3_units[0].xpath(".//x:p[contains(@class, 'lg-tr')]", namespaces=ns) == []
    tr_nodes = part3_units[1].xpath(".//x:p[contains(@class, 'lg-tr')]", namespaces=ns)
    assert len(tr_nodes) == 1
    assert "lg-heading-tr" in (tr_nodes[0].get("class") or "").split()
    assert tr_nodes[0].text == "Страна потерянных вещей"

    # 3. Story chapter 1 keeps number 1 (note id ln-ch01-001) and does not recap the part divider.
    ch1_root = chapters["sec-ch1"].root
    ch1_section = ch1_root.xpath(".//x:section", namespaces=ns)[0]
    assert ch1_section.get(f"{{{_EPUB_NAMESPACE}}}type") == "chapter"
    assert "linguary-previously" not in etree.tostring(ch1_root, encoding="unicode")
    ch1_notes = ch1_section.xpath(".//x:ol[@class='lg-notes']/x:li", namespaces=ns)
    assert len(ch1_notes) == 1
    assert ch1_notes[0].get("id") == "ln-ch01-001"

    # 4. Bare part divider ("PART TWO") stays source-only even when layout has results.
    bare_root = chapters["sec-part-bare"].root
    assert bare_root.xpath(".//x:p[@class='lg-tr']", namespaces=ns) == []
    assert bare_root.xpath(".//x:ol[@class='lg-notes']", namespaces=ns) == []
    assert "ЧАСТЬ ВТОРАЯ" not in etree.tostring(bare_root, encoding="unicode")

    # 5. Ordinary front matter (cover and title page) stays source-only even when layout has results.
    cover_root = chapters["sec-cover"].root
    assert cover_root.xpath(".//x:p[@class='lg-tr']", namespaces=ns) == []
    assert cover_root.xpath(".//x:ol[@class='lg-notes']", namespaces=ns) == []
    assert "Обложка Эверлоста" not in etree.tostring(cover_root, encoding="unicode")

    renderer = _ChapterRenderer(request=request, opaque=opaque, warnings=warnings)
    rendered_title = renderer.render(title_page, number=0, previous=None, is_front_matter=True)
    assert rendered_title.root.xpath(".//x:p[@class='lg-tr']", namespaces=ns) == []
    assert rendered_title.root.xpath(".//x:ol[@class='lg-notes']", namespaces=ns) == []
    assert "Эверлост" not in etree.tostring(rendered_title.root, encoding="unicode")

    # 6. Meaningful part divider without layout falls back cleanly to source-only.
    no_layout_request = EpubWriteRequest(document=doc, target_path="output.epub", layout=None)
    no_layout_chapters = {
        chapter.section_id: chapter
        for chapter in _render_chapters(no_layout_request, opaque=opaque, warnings=warnings)
    }
    plain_part1 = no_layout_chapters["sec-part1"].root
    assert plain_part1.xpath(".//x:p[@class='lg-tr']", namespaces=ns) == []
    assert plain_part1.xpath(".//x:ol[@class='lg-notes']", namespaces=ns) == []
    assert "Afterlights" in "".join(plain_part1.itertext())


def test_epub_writer_prunes_unreferenced_resources_and_preserves_dc_rights_description(tmp_path) -> None:
    """WP2: layout export drops unreferenced CSS/xpgt/images, keeps referenced ones, and transfers dc:rights/description."""
    import zipfile
    from dataclasses import replace
    from linguary.adapters.epub.writer import EpubExportWriter
    from linguary.domain import DocumentResource, SupportStatus

    img_used = tmp_path / "used.png"
    img_used.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    img_unused = tmp_path / "unused.png"
    img_unused.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    css_unused = tmp_path / "hp_style.css"
    css_unused.write_text("body { color: black; }", encoding="utf-8")
    xpgt_unused = tmp_path / "page-template.xpgt"
    xpgt_unused.write_text("<ade:template/>", encoding="utf-8")

    # Build a minimal source EPUB carrying dc:rights and dc:description for zero-migration fallback test.
    source_epub = tmp_path / "source.epub"
    with zipfile.ZipFile(source_epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:title>Book</dc:title><dc:language>en</dc:language>'
            '<dc:rights>Copyright 2026 Author</dc:rights>'
            '<dc:description>A classic story.</dc:description>'
            '</metadata><manifest/><spine/></package>',
        )

    img_block = DocumentBlock(
        id="b-img",
        section_id="sec-ch1",
        type=BlockType.IMAGE,
        order=0,
        text="",
        source_reference=SourceReference("Text/ch1.xhtml", "/body/img[1]"),
        attributes={"src": "../Images/fig%201.png", "alt": "Figure"},
    )
    text_block = DocumentBlock(
        id="b-txt",
        section_id="sec-ch1",
        type=BlockType.PARAGRAPH,
        order=1,
        text="Hello world.",
        source_reference=SourceReference("Text/ch1.xhtml", "/body/p[1]"),
    )
    section = DocumentSection(
        id="sec-ch1",
        document_id="book-wp2",
        title="Chapter 1",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(img_block, text_block),
    )
    doc = CanonicalDocument(
        id="book-wp2",
        metadata=BookMetadata(title="Book"),
        source_language="en",
        target_language="ru",
        sections=(section,),
        resources=(
            DocumentResource("r-img-used", "Images/fig 1.png", "image/png", SupportStatus.SUPPORTED),
            DocumentResource("r-img-unused", "Images/logo.png", "image/png", SupportStatus.SUPPORTED),
            DocumentResource("r-css", "Styles/hp_style.css", "text/css", SupportStatus.SUPPORTED),
            DocumentResource("r-xpgt", "page-template.xpgt", "application/vnd.adobe-page-template+xml", SupportStatus.SUPPORTED),
            DocumentResource("r-missing-unused", "Images/gone.png", "image/png", SupportStatus.SUPPORTED),
        ),
    )
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    layout = build_book_layout(
        LayoutInputs(document=doc, results={}, analyses={}, concepts=(), reader_level="a2")
    )
    target = tmp_path / "out.epub"
    exported = EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(target),
            source_epub_path=str(source_epub),
            stored_resource_paths={
                "Images/fig 1.png": str(img_used),
                "Images/logo.png": str(img_unused),
                "Styles/hp_style.css": str(css_unused),
                "page-template.xpgt": str(xpgt_unused),
            },
            layout=layout,
        )
    )

    assert exported.warnings == ()
    with zipfile.ZipFile(target) as zf:
        names = set(zf.namelist())
        opf = zf.read("OEBPS/content.opf").decode("utf-8")
        ch1_xhtml = zf.read("OEBPS/Text/ch1.xhtml").decode("utf-8")
    assert "OEBPS/Images/fig 1.png" in names
    assert "../Images/fig%201.png" in ch1_xhtml
    assert "<img" in ch1_xhtml
    assert "OEBPS/Images/logo.png" not in names
    assert "OEBPS/Styles/hp_style.css" not in names
    assert "OEBPS/page-template.xpgt" not in names
    assert "Copyright 2026 Author" in opf
    assert "A classic story." in opf

    # Partial BookMetadata (rights set, description None) keeps own rights and falls back to source description.
    doc_partial = replace(
        doc,
        metadata=BookMetadata(title="Book", rights="Custom Rights", description=None),
    )
    target_partial = tmp_path / "out_partial.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc_partial,
            target_path=str(target_partial),
            source_epub_path=str(source_epub),
            stored_resource_paths={"Images/fig 1.png": str(img_used)},
            layout=layout,
        )
    )
    with zipfile.ZipFile(target_partial) as zf:
        opf_partial = zf.read("OEBPS/content.opf").decode("utf-8")
    assert "Custom Rights" in opf_partial
    assert "A classic story." in opf_partial


def test_clean_dc_text_strips_html_and_applies_across_import_fallback_and_reexport(tmp_path) -> None:
    """WP7: clean_dc_text cleans HTML in dc:description/rights on import, fallback read, and DB re-export."""
    import zipfile

    from lxml import etree

    from linguary.adapters.epub.inline import clean_dc_text
    from linguary.adapters.epub.reader import EbookLibEpubReader
    from linguary.adapters.epub.writer import EpubExportWriter, _read_source_dc_metadata
    from linguary.application.ports.epub import EpubReadRequest

    assert clean_dc_text(None) is None
    assert clean_dc_text("   \n\t ") is None
    assert clean_dc_text("<p>  &nbsp; </p>") is None
    assert clean_dc_text("<p>Text <em>here</em>") == "Text here"
    assert clean_dc_text("<p>Text <em>here</em>.</p>") == "Text here."
    assert clean_dc_text("<p>First.</p><p>Second.</p>") == "First. Second."
    assert clean_dc_text("Line 1<br/>Line 2") == "Line 1 Line 2"
    assert clean_dc_text("Tom &amp; Jerry &mdash; Classic") == "Tom & Jerry — Classic"
    assert clean_dc_text("A & B") == "A & B"

    source_epub = tmp_path / "dirty_dc.epub"
    with zipfile.ZipFile(source_epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:uuid:dirty-dc</dc:identifier>'
            "<dc:title>Book</dc:title><dc:language>en</dc:language>"
            "<dc:rights>&lt;p&gt;Copyright &amp;copy; 2026 &lt;b&gt;Author&lt;/b&gt;&lt;/p&gt;</dc:rights>"
            "<dc:description>&lt;p&gt;Text &lt;em&gt;here&lt;/em&gt;&lt;/p&gt;&lt;p&gt;More &amp;amp; details.&lt;/p&gt;</dc:description>"
            "</metadata>"
            '<manifest><item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="ch1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch 1</title></head>'
            "<body><h1>Chapter 1</h1><p>Hello world.</p></body></html>",
        )

    # 1. Import cleans dc:rights and dc:description.
    imported = EbookLibEpubReader().read(
        EpubReadRequest(book_id="dirty-dc", source_path=str(source_epub), target_language="ru")
    )
    assert imported.document.metadata.rights == "Copyright © 2026 Author"
    assert imported.document.metadata.description == "Text here More & details."

    # 2. Fallback _read_source_dc_metadata cleans HTML.
    assert _read_source_dc_metadata(str(source_epub)) == (
        "Copyright © 2026 Author",
        "Text here More & details.",
    )

    # 3. Re-exporting an already-imported DB document with dirty HTML in BookMetadata cleans in _append_metadata.
    dirty_doc = CanonicalDocument(
        id="dirty-db",
        metadata=BookMetadata(
            title="Book",
            rights="<p>Rights <em>kept</em></p>",
            description="<p>Text <em>here</em>",
        ),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-ch1",
                document_id="dirty-db",
                title="Chapter 1",
                order=0,
                source_resource_path="ch1.xhtml",
                blocks=(_block("sec-ch1", "b1", "Hello.", BlockType.PARAGRAPH, 0),),
            ),
        ),
    )
    target = tmp_path / "reexported.epub"
    EpubExportWriter().write(EpubWriteRequest(document=dirty_doc, target_path=str(target)))
    with zipfile.ZipFile(target) as zf:
        opf_root = etree.fromstring(zf.read("OEBPS/content.opf"))
    dc_ns = "{http://purl.org/dc/elements/1.1/}"
    assert opf_root.findtext(f".//{dc_ns}rights") == "Rights kept"
    assert opf_root.findtext(f".//{dc_ns}description") == "Text here"


def test_cover_image_property_and_clean_lg_cover_for_img_svg_and_synthetic_pages(tmp_path) -> None:
    """WP7: cover-image property is set on img & opaque SVG covers, clean .lg-cover rendered, synthetic pages safe."""
    import zipfile

    from lxml import etree

    from linguary.adapters.epub.writer import EpubExportWriter, _OPF_NAMESPACE, _XHTML_NAMESPACE
    from linguary.application.layout.ipa_reference import IpaSymbol
    from linguary.domain import DocumentResource, SupportStatus

    cover_png = tmp_path / "cover.png"
    cover_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    # 1. Book with BlockType.IMAGE cover + synthetic pages (legend, ipa-key).
    cover_sec = DocumentSection(
        id="sec-cover",
        document_id="book-cov",
        title="Cover",
        order=0,
        source_resource_path="Text/cover.xhtml",
        blocks=(
            DocumentBlock(
                id="b-cov-img",
                section_id="sec-cover",
                type=BlockType.IMAGE,
                order=0,
                text="",
                source_reference=SourceReference("Text/cover.xhtml", "/html[1]/body[1]/img[1]"),
                attributes={"src": "../Images/cover.png", "alt": "Cover", "anchor_ids": "cov-anchor"},
            ),
        ),
    )
    ch1_sec = DocumentSection(
        id="sec-ch1",
        document_id="book-cov",
        title="Chapter 1",
        order=1,
        source_resource_path="Text/ch1.xhtml",
        blocks=(_block("sec-ch1", "b-c1", "Story begins.", BlockType.PARAGRAPH, 0),),
    )
    doc_img = CanonicalDocument(
        id="book-cov",
        metadata=BookMetadata(title="Book"),
        source_language="en",
        target_language="ru",
        sections=(cover_sec, ch1_sec),
        resources=(
            DocumentResource("r-cov", "Images/cover.png", "image/png", SupportStatus.SUPPORTED),
        ),
    )
    layout_with_synthetic = BookLayout(
        chapters={},
        legend=("Line one.",),
        ipa_key=(IpaSymbol("e", "bed /bed/", "э"),),
        who_is_who=(),
        features=LayoutFeatures(False, False, frozenset(), True, False, False, frozenset()),
    )
    out_img = tmp_path / "out_img.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc_img,
            target_path=str(out_img),
            stored_resource_paths={"Images/cover.png": str(cover_png)},
            layout=layout_with_synthetic,
        )
    )
    with zipfile.ZipFile(out_img) as zf:
        opf = etree.fromstring(zf.read("OEBPS/content.opf"))
        cover_root = etree.fromstring(zf.read("OEBPS/Text/cover.xhtml"))
    items = {
        item.get("href"): item.get("properties")
        for item in opf.iter(f"{{{_OPF_NAMESPACE}}}item")
    }
    assert items["Images/cover.png"] == "cover-image"
    ns = {"x": _XHTML_NAMESPACE}
    assert cover_root.xpath(".//x:div[contains(@class, 'lg-unit')]", namespaces=ns) == []
    assert cover_root.xpath(".//x:p[contains(@class, 'lg-src')]", namespaces=ns) == []
    cover_divs = cover_root.xpath(".//x:div[@class='lg-cover']", namespaces=ns)
    assert len(cover_divs) == 1
    assert cover_divs[0].get("id") == "cov-anchor"
    assert len(cover_divs[0].xpath("./x:img[@src='../Images/cover.png']", namespaces=ns)) == 1

    # 2. Book with opaque SVG cover (<svg><image xlink:href="..."/></svg>).
    svg_source = tmp_path / "svg_source.epub"
    with zipfile.ZipFile(svg_source, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/><manifest/><spine/></package>',
        )
        zf.writestr(
            "OEBPS/cover.xhtml",
            '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
            "<head><title>Cover</title></head><body>"
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 100 100">'
            '<image width="100" height="100" xlink:href="Images/cover.png"/>'
            "</svg></body></html>",
        )
    svg_cover_sec = DocumentSection(
        id="sec-svg-cover",
        document_id="book-svg",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(
            DocumentBlock(
                id="b-svg-cov",
                section_id="sec-svg-cover",
                type=BlockType.OTHER,
                order=0,
                text="",
                source_reference=SourceReference("cover.xhtml", "/html[1]/body[1]/svg[1]"),
                support_status=SupportStatus.PRESERVE_OPAQUE,
            ),
        ),
    )
    ch1_svg = DocumentSection(
        id="sec-ch1-svg",
        document_id="book-svg",
        title="Chapter 1",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=(_block("sec-ch1-svg", "b-c1-svg", "Hello.", BlockType.PARAGRAPH, 0),),
    )
    doc_svg = CanonicalDocument(
        id="book-svg",
        metadata=BookMetadata(title="SVG Book"),
        source_language="en",
        target_language="ru",
        sections=(svg_cover_sec, ch1_svg),
        resources=(
            DocumentResource("r-cov-svg", "Images/cover.png", "image/png", SupportStatus.SUPPORTED),
        ),
    )
    out_svg = tmp_path / "out_svg.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc_svg,
            target_path=str(out_svg),
            source_epub_path=str(svg_source),
            stored_resource_paths={"Images/cover.png": str(cover_png)},
            layout=layout_with_synthetic,
        )
    )
    with zipfile.ZipFile(out_svg) as zf:
        opf_svg = etree.fromstring(zf.read("OEBPS/content.opf"))
        svg_cover_root = etree.fromstring(zf.read("OEBPS/cover.xhtml"))
    items_svg = {
        item.get("href"): item.get("properties")
        for item in opf_svg.iter(f"{{{_OPF_NAMESPACE}}}item")
    }
    assert items_svg["Images/cover.png"] == "cover-image"
    assert svg_cover_root.xpath(".//x:div[contains(@class, 'lg-unit')]", namespaces=ns) == []
    svg_cover_divs = svg_cover_root.xpath(".//x:div[@class='lg-cover']", namespaces=ns)
    assert len(svg_cover_divs) == 1
    assert any(node.tag.endswith("svg") for node in svg_cover_divs[0].iter())

    # 3. Book WITHOUT cover section WITH synthetic pages (legend + ipa-key) does not fail.
    doc_no_cover = CanonicalDocument(
        id="book-no-cov",
        metadata=BookMetadata(title="No Cover"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-ch1-nc",
                document_id="book-no-cov",
                title="Chapter 1",
                order=0,
                source_resource_path="ch1.xhtml",
                blocks=(_block("sec-ch1-nc", "b-nc", "Just text.", BlockType.PARAGRAPH, 0),),
            ),
        ),
    )
    out_no_cov = tmp_path / "out_no_cov.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc_no_cover,
            target_path=str(out_no_cov),
            layout=layout_with_synthetic,
        )
    )
    with zipfile.ZipFile(out_no_cov) as zf:
        opf_nc = etree.fromstring(zf.read("OEBPS/content.opf"))
    assert all(
        item.get("properties") != "cover-image"
        for item in opf_nc.iter(f"{{{_OPF_NAMESPACE}}}item")
    )


def test_leading_empty_pagebreak_removed_before_reserve_and_ids_transferred_to_section(tmp_path) -> None:
    """WP7: leading empty pagebreak (PAGE_BREAK and opaque p.pagebreak) drops before _reserve_opaque_ids and moves id to section."""
    import zipfile

    from lxml import etree

    from linguary.adapters.epub.writer import EpubExportWriter, _EPUB_NAMESPACE, _XHTML_NAMESPACE
    from linguary.domain import InlineAnnotation, InlineAnnotationType, SupportStatus

    source_epub = tmp_path / "pb_source.epub"
    with zipfile.ZipFile(source_epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/><manifest/><spine/></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch 1</title></head><body>'
            '<p class="pagebreak" id="ch1-top"><span id="ch1-extra">&#160;</span></p>'
            "<h1>Chapter 1</h1>"
            '<p class="pagebreak" id="mid-pb">&#160;</p>'
            "<p>Opening text.</p>"
            "</body></html>",
        )

    pb_opaque = DocumentBlock(
        id="b-pb-top",
        section_id="sec-ch1",
        type=BlockType.OTHER,
        order=0,
        text="\xa0",
        source_reference=SourceReference("ch1.xhtml", "/html[1]/body[1]/p[1]", element_id="ch1-top"),
        support_status=SupportStatus.PRESERVE_OPAQUE,
        attributes={"anchor_ids": "ch1-top ch1-extra"},
    )
    ch1_heading = _block("sec-ch1", "b-c1-h", "Chapter 1", BlockType.HEADING, 1)
    pb_mid = DocumentBlock(
        id="b-pb-mid",
        section_id="sec-ch1",
        type=BlockType.OTHER,
        order=2,
        text="\xa0",
        source_reference=SourceReference("ch1.xhtml", "/html[1]/body[1]/p[2]", element_id="mid-pb"),
        support_status=SupportStatus.PRESERVE_OPAQUE,
        attributes={"anchor_ids": "mid-pb"},
    )
    ch1_p = DocumentBlock(
        id="b-c1-p",
        section_id="sec-ch1",
        type=BlockType.PARAGRAPH,
        order=3,
        text="See top and extra.",
        source_reference=SourceReference("ch1.xhtml", "/html[1]/body[1]/p[3]"),
        inline_annotations=(
            InlineAnnotation(InlineAnnotationType.LINK, 4, 7, "ch1.xhtml#ch1-top"),
            InlineAnnotation(InlineAnnotationType.LINK, 12, 17, "ch1.xhtml#ch1-extra"),
        ),
    )
    ch2_pb_supported = DocumentBlock(
        id="b-pb-sup",
        section_id="sec-ch2",
        type=BlockType.PAGE_BREAK,
        order=0,
        text="",
        source_reference=SourceReference("ch2.xhtml", "/html[1]/body[1]/span[1]"),
        support_status=SupportStatus.SUPPORTED,
        attributes={"anchor_ids": "ch2-top"},
    )
    ch2_p = DocumentBlock(
        id="b-c2-p",
        section_id="sec-ch2",
        type=BlockType.PARAGRAPH,
        order=1,
        text="Back to chapter 1 or chapter 2.",
        source_reference=SourceReference("ch2.xhtml", "/html[1]/body[1]/p[1]"),
        inline_annotations=(
            InlineAnnotation(InlineAnnotationType.LINK, 8, 17, "ch1.xhtml#ch1-top"),
            InlineAnnotation(InlineAnnotationType.LINK, 21, 30, "ch2.xhtml#ch2-top"),
        ),
    )
    doc = CanonicalDocument(
        id="book-pb",
        metadata=BookMetadata(title="PB Book"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-ch1",
                document_id="book-pb",
                title="Chapter 1",
                order=0,
                source_resource_path="ch1.xhtml",
                blocks=(pb_opaque, ch1_heading, pb_mid, ch1_p),
            ),
            DocumentSection(
                id="sec-ch2",
                document_id="book-pb",
                title="Chapter 2",
                order=1,
                source_resource_path="ch2.xhtml",
                blocks=(ch2_pb_supported, ch2_p),
            ),
        ),
    )
    out = tmp_path / "pb_out.epub"
    exported = EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(out),
            source_epub_path=str(source_epub),
        )
    )
    assert exported.warnings == ()

    ns = {"x": _XHTML_NAMESPACE}
    with zipfile.ZipFile(out) as zf:
        ch1_root = etree.fromstring(zf.read("OEBPS/ch1.xhtml"))
        ch2_root = etree.fromstring(zf.read("OEBPS/ch2.xhtml"))

    ch1_sec = ch1_root.xpath(".//x:section", namespaces=ns)[0]
    assert ch1_sec.get(f"{{{_EPUB_NAMESPACE}}}type") == "chapter"
    assert ch1_sec.get("id") == "ch1-top"
    assert ch1_sec.xpath(".//x:div[@class='linguary-anchors']/x:span[@id='ch1-extra']", namespaces=ns)
    # Leading p.pagebreak removed, mid-chapter p.pagebreak kept.
    pagebreaks = ch1_sec.xpath(".//x:p[@class='pagebreak']", namespaces=ns)
    assert [pb.get("id") for pb in pagebreaks] == ["mid-pb"]
    assert {a.get("href") for a in ch1_sec.xpath(".//x:a", namespaces=ns)} == {
        "#ch1-top",
        "#ch1-extra",
    }

    ch2_sec = ch2_root.xpath(".//x:section", namespaces=ns)[0]
    assert ch2_sec.get("id") == "ch2-top"
    assert ch2_sec.xpath(".//*[@epub:type='pagebreak']", namespaces={**_ns_epub()}) == []
    assert {a.get("href") for a in ch2_sec.xpath(".//x:a", namespaces=ns)} == {
        "ch1.xhtml#ch1-top",
        "#ch2-top",
    }


def _ns_epub() -> dict[str, str]:
    from linguary.adapters.epub.writer import _EPUB_NAMESPACE

    return {"epub": _EPUB_NAMESPACE}


def test_multibook_front_matter_preserves_chapter_numbering_and_previous_recap() -> None:
    """WP7: title/dedication between books stays source-only and does not shift chapter numbers or Previously in."""
    from lxml import etree

    from linguary.adapters.epub.writer import _EPUB_NAMESPACE, _XHTML_NAMESPACE
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.domain import (
        BlockProcessingResult,
        BlockTreatment,
        GlossaryHint,
        LearningMaterial,
    )

    cover = DocumentSection(
        id="sec-cover",
        document_id="multi-1",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(_block("sec-cover", "b-cov", "", BlockType.IMAGE, 0),),
    )
    title1 = DocumentSection(
        id="sec-title1",
        document_id="multi-1",
        title="Title Page",
        order=1,
        source_resource_path="title1.xhtml",
        blocks=(_block("sec-title1", "b-t1", "The First Chronicle", BlockType.HEADING, 0),),
    )
    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="multi-1",
        title="Chapter 1",
        order=2,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "b-c1-h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "b-c1-p", "Alice opened the door.", BlockType.PARAGRAPH, 1),
        ),
    )
    title2 = DocumentSection(
        id="sec-title2",
        document_id="multi-1",
        title="Title Page",
        order=3,
        source_resource_path="title2.xhtml",
        blocks=(_block("sec-title2", "b-t2", "The Second Chronicle", BlockType.HEADING, 0),),
    )
    ded2 = DocumentSection(
        id="sec-ded2",
        document_id="multi-1",
        title="Dedication",
        order=4,
        source_resource_path="ded2.xhtml",
        blocks=(_block("sec-ded2", "b-d2", "For my sister.", BlockType.PARAGRAPH, 0),),
    )
    ch2 = DocumentSection(
        id="sec-ch2",
        document_id="multi-1",
        title="Chapter 2",
        order=5,
        source_resource_path="ch2.xhtml",
        blocks=(
            _block("sec-ch2", "b-c2-h", "Chapter 2", BlockType.HEADING, 0),
            _block("sec-ch2", "b-c2-p", "She stepped outside.", BlockType.PARAGRAPH, 1),
        ),
    )
    doc = CanonicalDocument(
        id="multi-1",
        metadata=BookMetadata(title="Omnibus"),
        source_language="en",
        target_language="ru",
        sections=(cover, title1, ch1, title2, ded2, ch2),
    )
    results = {
        "b-c1-p": BlockProcessingResult(
            "b-c1-p",
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("opened", "открыла", ""),),
        ),
        "b-d2": BlockProcessingResult(
            "b-d2",
            BlockTreatment.TRANSLATE,
            translated_text="Для моей сестры.",
        ),
        "b-c2-p": BlockProcessingResult(
            "b-c2-p",
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("stepped", "шагнула", ""),),
        ),
    }
    materials = {
        "sec-ch1": LearningMaterial(section_id="sec-ch1", chapter_summary="Alice opened the door."),
        "sec-title2": LearningMaterial(section_id="sec-title2", chapter_summary="Must not recap title2."),
        "sec-ded2": LearningMaterial(section_id="sec-ded2", chapter_summary="Must not recap ded2."),
        "sec-ch2": LearningMaterial(section_id="sec-ch2", chapter_summary="She stepped outside."),
    }
    layout = build_book_layout(
        LayoutInputs(document=doc, results=results, analyses=(), concepts=(), reader_level="a2")
    )
    request = EpubWriteRequest(
        document=doc,
        target_path="multi.epub",
        layout=layout,
        learning_materials=materials,
    )
    chapters = _render_chapters(request, opaque=_OpaqueSource(None), warnings=_ExportWarnings())
    assert [c.section_id for c in chapters] == [
        "sec-cover",
        "sec-title1",
        "sec-ch1",
        "sec-title2",
        "sec-ded2",
        "sec-ch2",
    ]
    leading, rest = _split_leading_front_matter(chapters, request)
    assert [c.section_id for c in leading] == ["sec-cover", "sec-title1"]
    assert [c.section_id for c in rest] == ["sec-ch1", "sec-title2", "sec-ded2", "sec-ch2"]

    by_id = {c.section_id: c.root for c in chapters}
    ns = {"x": _XHTML_NAMESPACE}

    # Mid-book title2 & ded2 are source-only frontmatter with no translation or recap.
    for mid_id in ("sec-title2", "sec-ded2"):
        sec = by_id[mid_id].xpath(".//x:section", namespaces=ns)[0]
        assert sec.get(f"{{{_EPUB_NAMESPACE}}}type") == "frontmatter"
        html = etree.tostring(by_id[mid_id], encoding="unicode")
        assert "lg-tr" not in html
        assert "linguary-previously" not in html
        assert "Для моей сестры." not in html

    # Chapter 1 is ln-ch01-001; Chapter 2 is ln-ch02-001 and recaps Chapter 1 (not ded2/title2).
    ch1_notes = by_id["sec-ch1"].xpath(".//x:ol[@class='lg-notes']/x:li", namespaces=ns)
    assert [n.get("id") for n in ch1_notes] == ["ln-ch01-001"]
    ch2_notes = by_id["sec-ch2"].xpath(".//x:ol[@class='lg-notes']/x:li", namespaces=ns)
    assert [n.get("id") for n in ch2_notes] == ["ln-ch02-001"]
    ch2_text = "".join(by_id["sec-ch2"].itertext())
    assert "Previously in Chapter 1" in ch2_text
    assert "Alice opened the door." in ch2_text
    assert "Must not recap" not in ch2_text


def test_export_omits_pronunciation_sources_pages_and_record_links(tmp_path) -> None:
    """Exported EPUB omits pronunciation-sources XHTML/JSON and `<link rel="record">` while keeping linear spine items."""
    import zipfile
    from lxml import etree

    from linguary.adapters.epub.writer import (
        _OPF_NAMESPACE,
        EpubExportWriter,
        verify_exported_epub,
    )
    from linguary.adapters.pronunciation.source import (
        UK_SOURCE_ID,
        UK_SOURCE_URI,
        UK_SOURCE_VERSION,
    )
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.domain import BlockProcessingResult, BlockTreatment
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    block = _block("sec-ch1", "b1", "The colonel nodded.", BlockType.PARAGRAPH, 0)
    section = DocumentSection(
        id="sec-ch1",
        document_id="book-linear-no",
        title="Chapter 1",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(block,),
    )
    doc = CanonicalDocument(
        id="book-linear-no",
        metadata=BookMetadata(title="Linear Check"),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    start = block.text.index("colonel")
    evidence = PronunciationEvidence(
        source_id=UK_SOURCE_ID,
        source_version=UK_SOURCE_VERSION,
        entry_id="en_UK.tsv.gz:1:colonel",
        sense_id=None,
        part_of_speech=None,
        dictionary_form="colonel",
        dictionary_ipa="ˈkɜːnəl",
        attribution="Wiktionary / Kaikki",
        kind="lexicon_form",
        license_id="CC-BY-SA-4.0",
        source_uri=UK_SOURCE_URI,
    )
    results = {
        block.id: BlockProcessingResult(
            block_id=block.id,
            treatment=BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                PronunciationAssistance(
                    SourceAnchor(block.id, start, start + len("colonel"), "colonel"),
                    "colonel",
                    "ˈkɜːnəl",
                    "uk",
                    "ph-colonel",
                    evidence,
                ),
            ),
        )
    }
    layout = build_book_layout(
        LayoutInputs(document=doc, results=results, analyses=(), concepts=(), reader_level="a2")
    )
    target = tmp_path / "linear-no.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(target),
            block_results=results,
            layout=layout,
        )
    )
    assert verify_exported_epub(target) == ()
    with zipfile.ZipFile(target) as zf:
        names = set(zf.namelist())
        opf = etree.fromstring(zf.read("OEBPS/content.opf"))
        manifest_by_id = {
            item.get("id"): item.get("href")
            for item in opf.iter(f"{{{_OPF_NAMESPACE}}}item")
        }
        itemrefs = [
            (manifest_by_id.get(ref.get("idref")), ref.get("linear"))
            for ref in opf.iter(f"{{{_OPF_NAMESPACE}}}itemref")
        ]
        record_links = [
            el
            for el in opf.iter(f"{{{_OPF_NAMESPACE}}}link")
            if el.get("rel") == "record"
        ]
    assert not any("pronunciation-sources" in name for name in names)
    assert record_links == []
    assert all(linear is None for _, linear in itemrefs)


def test_standalone_ipa_layout_cap_exports_without_pronunciation_sources_json(tmp_path) -> None:
    """Exported EPUB keeps only layout-capped standalone IPA without generating `pronunciation-sources.json`."""
    import zipfile

    from linguary.adapters.epub.writer import EpubExportWriter, verify_exported_epub
    from linguary.adapters.pronunciation.source import (
        UK_SOURCE_ID,
        UK_SOURCE_URI,
        UK_SOURCE_VERSION,
    )
    from linguary.application.layout.book import (
        MAX_STANDALONE_IPA_PER_CHAPTER,
        LayoutInputs,
        build_book_layout,
    )
    from linguary.domain import BlockProcessingResult, BlockTreatment
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    def _evidence(entry_id: str, form: str, ipa: str) -> PronunciationEvidence:
        return PronunciationEvidence(
            source_id=UK_SOURCE_ID,
            source_version=UK_SOURCE_VERSION,
            entry_id=entry_id,
            sense_id=None,
            part_of_speech=None,
            dictionary_form=form,
            dictionary_ipa=ipa,
            attribution="Wiktionary / Kaikki",
            kind="lexicon_form",
            license_id="CC-BY-SA-4.0",
            source_uri=UK_SOURCE_URI,
        )

    rare_words = [
        ("colonel", "kˈɜːnəl"),
        ("draught", "dɹˈɑːft"),
        ("quay", "kˈiː"),
        ("victual", "vˈɪtəl"),
        ("indict", "ɪndˈaɪt"),
        ("phlegm", "flˈɛm"),
        ("yacht", "jˈɒt"),
        ("choir", "kwˈaɪə"),
        ("epitome", "ɪpˈɪtəmi"),
        ("hyperbole", "haɪpˈɜːbəli"),
        ("awry", "əɹˈaɪ"),
        ("subtle", "sˈʌtəl"),
        ("chaos", "kˈeɪɒs"),
        ("debris", "dˈɛbɹiː"),
        ("gauge", "ɡˈeɪdʒ"),
        ("niche", "nˈiːʃ"),
        ("quinoa", "kˈiːnwɑː"),
        ("rendezvous", "ɹˈɒndeɪvuː"),
    ]
    assert len(rare_words) > MAX_STANDALONE_IPA_PER_CHAPTER
    neutral_pad = " " + " ".join(["plain"] * 2700)
    text = "The water met " + " ".join(w for w, _ in rare_words) + neutral_pad + "."
    block = _block("sec-ch1", "b1", text, BlockType.PARAGRAPH, 0)
    section = DocumentSection(
        id="sec-ch1",
        document_id="book-ipa-prune",
        title="Chapter 1",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(block,),
    )
    doc = CanonicalDocument(
        id="book-ipa-prune",
        metadata=BookMetadata(title="IPA Prune"),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    assistances: list[PronunciationAssistance] = []
    for idx, (word, ipa) in enumerate([("water", "wˈɔːtə"), *rare_words], start=1):
        start = text.index(word)
        ev = _evidence(f"en_UK.txt:{idx}:{word}", word, ipa)
        assistances.append(
            PronunciationAssistance(
                SourceAnchor(block.id, start, start + len(word), word),
                word,
                ipa,
                "uk",
                f"ph-{word}",
                ev,
            )
        )
    results = {
        block.id: BlockProcessingResult(
            block_id=block.id,
            treatment=BlockTreatment.READ_AS_IS,
            pronunciation_assistances=tuple(assistances),
        )
    }
    layout = build_book_layout(
        LayoutInputs(document=doc, results=results, analyses=(), concepts=(), reader_level="a2")
    )
    target = tmp_path / "pruned-ipa.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(target),
            block_results=results,
            layout=layout,
        )
    )
    assert verify_exported_epub(target) == ()
    layout_visible_forms = {
        item.note.term
        for chapter in layout.chapters.values()
        for grouped in chapter.units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa and item.note.term is not None
    }
    assert "water" not in layout_visible_forms
    assert len(layout_visible_forms) == MAX_STANDALONE_IPA_PER_CHAPTER
    assert layout_visible_forms <= {w for w, _ in rare_words}
    with zipfile.ZipFile(target) as zf:
        assert not any("pronunciation-sources" in name for name in zf.namelist())


def test_chapter_heading_order_with_vignettes_and_aside_previously(tmp_path) -> None:
    """Chapter puts leading headings (+ vignettes) before lg-front/aside.linguary-previously, but not standalone images."""
    from linguary.adapters.epub.writer import (
        _XHTML_NAMESPACE,
        _ExportWarnings,
        _OpaqueSource,
        _render_chapters,
    )
    from linguary.application.layout.book import BookLayout, ChapterLayout
    from linguary.application.layout.legend import LayoutFeatures
    from linguary.domain import LearningMaterial

    def _img(sec_id: str, bid: str, order: int, src: str) -> DocumentBlock:
        return DocumentBlock(
            id=bid,
            section_id=sec_id,
            type=BlockType.IMAGE,
            order=order,
            text="",
            source_reference=SourceReference(f"{sec_id}.xhtml", f"/body/img[{order + 1}]"),
            attributes={"src": src, "alt": ""},
        )

    sec1 = DocumentSection(
        id="sec-1",
        document_id="book-vig",
        title="Chapter One",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-1", "c1-h", "Chapter One", BlockType.HEADING, 0),
            _block("sec-1", "c1-p", "Opening.", BlockType.PARAGRAPH, 1),
        ),
    )
    # Case A: [IMAGE(vignette), HEADING, HEADING, PARAGRAPH]
    sec2 = DocumentSection(
        id="sec-2",
        document_id="book-vig",
        title="Chapter Two",
        order=1,
        source_resource_path="ch2.xhtml",
        blocks=(
            _img("sec-2", "c2-img", 0, "vig.png"),
            _block("sec-2", "c2-h1", "CHAPTER TWO", BlockType.HEADING, 1),
            _block("sec-2", "c2-h2", "The Vanishing Glass", BlockType.HEADING, 2),
            _block("sec-2", "c2-p", "Nearly ten years had passed.", BlockType.PARAGRAPH, 3),
        ),
    )
    # Case B: [HEADING, IMAGE(divider), HEADING, PARAGRAPH]
    sec3 = DocumentSection(
        id="sec-3",
        document_id="book-vig",
        title="Chapter Three",
        order=2,
        source_resource_path="ch3.xhtml",
        blocks=(
            _block("sec-3", "c3-h1", "CHAPTER THREE", BlockType.HEADING, 0),
            _img("sec-3", "c3-img", 1, "div.png"),
            _block("sec-3", "c3-h2", "The Letters from No One", BlockType.HEADING, 2),
            _block("sec-3", "c3-p", "The escape of the boa constrictor.", BlockType.PARAGRAPH, 3),
        ),
    )
    # Case C: [IMAGE(story illustration), PARAGRAPH] (no leading heading)
    sec4 = DocumentSection(
        id="sec-4",
        document_id="book-vig",
        title="Chapter Four",
        order=3,
        source_resource_path="ch4.xhtml",
        blocks=(
            _img("sec-4", "c4-img", 0, "scene.png"),
            _block("sec-4", "c4-p", "Boom. They knocked again.", BlockType.PARAGRAPH, 1),
        ),
    )
    doc = CanonicalDocument(
        id="book-vig",
        metadata=BookMetadata(title="Vignette Book"),
        source_language="en",
        target_language="ru",
        sections=(sec1, sec2, sec3, sec4),
    )
    materials = {
        sec.id: LearningMaterial.for_chapter(
            section_id=sec.id,
            before_you_read=(),
            chapter_summary=f"Summary of {sec.title}.",
            language_notes=(),
        )
        for sec in (sec1, sec2, sec3)
    }
    layout = BookLayout(
        chapters={
            sec.id: ChapterLayout(sec.id, idx, {}, (), ())
            for idx, sec in enumerate((sec1, sec2, sec3, sec4), start=1)
        },
        legend=(),
        ipa_key=(),
        who_is_who=(),
        features=LayoutFeatures(
            has_translation=False,
            has_notes=False,
            labels=frozenset(),
            has_ipa=False,
            has_poems=False,
            has_speakers=False,
            sections=frozenset({"previously"}),
        ),
    )
    request = EpubWriteRequest(
        document=doc,
        target_path=str(tmp_path / "vig.epub"),
        learning_materials=materials,
        layout=layout,
    )
    rendered = {
        ch.section_id: ch.root
        for ch in _render_chapters(request, opaque=_OpaqueSource(None), warnings=_ExportWarnings())
    }
    ns = {"x": _XHTML_NAMESPACE}

    # Case A: vignette + 2 headings before lg-front, body paragraph after
    ch2_sec = rendered["sec-2"].xpath(".//x:body/x:section", namespaces=ns)[0]
    ch2_tags = [(el.tag.rpartition("}")[2], el.get("class") or "") for el in ch2_sec]
    assert [t for t, _ in ch2_tags] == ["div", "div", "div", "section", "div"]
    assert ch2_tags[3] == ("section", "lg-front")
    assert ch2_sec[3][0].tag.rpartition("}")[2] == "aside"
    assert ch2_sec[3][0].get("class") == "linguary-previously"
    # Consecutive headings: c2-h1 gets lg-unit-compact, c2-h2 does not.
    assert "lg-unit-compact" in ch2_tags[1][1].split()
    assert "lg-unit-compact" not in ch2_tags[2][1].split()

    # Case B: heading + divider + heading before lg-front, body paragraph after
    ch3_sec = rendered["sec-3"].xpath(".//x:body/x:section", namespaces=ns)[0]
    ch3_tags = [(el.tag.rpartition("}")[2], el.get("class") or "") for el in ch3_sec]
    assert [t for t, _ in ch3_tags] == ["div", "div", "div", "section", "div"]
    assert ch3_tags[3] == ("section", "lg-front")

    # Case C: no heading -> lg-front comes first, then illustration + paragraph
    ch4_sec = rendered["sec-4"].xpath(".//x:body/x:section", namespaces=ns)[0]
    ch4_tags = [(el.tag.rpartition("}")[2], el.get("class") or "") for el in ch4_sec]
    assert [t for t, _ in ch4_tags] == ["section", "div", "div"]
    assert ch4_tags[0] == ("section", "lg-front")


def test_opf_record_link_languages_xml_lang_landmarks_and_semantic_sources(tmp_path) -> None:
    """OPF uses <link rel='record'> (not <manifest>) for JSON, emits both dc:language, xml:lang, and valid landmarks."""
    import zipfile
    from lxml import etree
    from linguary.adapters.epub.writer import (
        _EPUB_NAMESPACE,
        EpubExportWriter,
        verify_exported_epub,
    )
    from linguary.adapters.pronunciation.source import (
        UK_SOURCE_ID,
        UK_SOURCE_URI,
        UK_SOURCE_VERSION,
    )
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.application.layout.who_is_who import WhoEntry
    from linguary.domain import BlockProcessingResult, BlockTreatment, ConceptType
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    xml_lang = "{http://www.w3.org/XML/1998/namespace}lang"
    epub_type = f"{{{_EPUB_NAMESPACE}}}type"

    cover = DocumentSection(
        id="sec-cover",
        document_id="book-meta",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(_block("sec-cover", "b-cov", "Cover", BlockType.HEADING, 0),),
    )
    title = DocumentSection(
        id="sec-title",
        document_id="book-meta",
        title="Title Page",
        order=1,
        source_resource_path="title.xhtml",
        blocks=(
            _block("sec-title", "b-t1", "The Book", BlockType.HEADING, 0),
            _block("sec-title", "b-t2", "By Author", BlockType.PARAGRAPH, 1),
        ),
    )
    dedication = DocumentSection(
        id="sec-ded",
        document_id="book-meta",
        title="Dedication",
        order=2,
        source_resource_path="dedication.xhtml",
        blocks=(
            _block("sec-ded", "b-d1", "For Jessica,", BlockType.PARAGRAPH, 0),
            _block("sec-ded", "b-d2", "who loves stories.", BlockType.PARAGRAPH, 1),
        ),
    )
    copyright_sec = DocumentSection(
        id="sec-copy",
        document_id="book-meta",
        title="Copyright",
        order=3,
        source_resource_path="copyright.xhtml",
        blocks=(
            _block(
                "sec-copy",
                "b-c1",
                "Copyright 2026 Author. All rights reserved.",
                BlockType.PARAGRAPH,
                0,
            ),
        ),
    )
    ch1_blocks = (
        _block("sec-ch1", "b-ch1-h1", "CHAPTER ONE", BlockType.HEADING, 0),
        _block("sec-ch1", "b-ch1-h2", "The Colonel", BlockType.HEADING, 1),
        DocumentBlock(
            id="b-ch1-sign",
            section_id="sec-ch1",
            type=BlockType.PARAGRAPH,
            order=2,
            text="PRIVET DRIVE",
            source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
            attributes={"align": "center"},
        ),
        _block("sec-ch1", "b-ch1-a1", "Mr. H. Potter", BlockType.QUOTE, 3),
        _block("sec-ch1", "b-ch1-a2", "The Cupboard under the Stairs", BlockType.QUOTE, 4),
        _block("sec-ch1", "b-ch1-a3", "4 Privet Drive", BlockType.QUOTE, 5),
        _block("sec-ch1", "b-ch1-a4", "Little Whinging", BlockType.QUOTE, 6),
        _block("sec-ch1", "b-ch1-p", "The colonel waited quietly.", BlockType.PARAGRAPH, 7),
    )
    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="book-meta",
        title="Chapter One",
        order=4,
        source_resource_path="ch1.xhtml",
        blocks=ch1_blocks,
    )
    doc = CanonicalDocument(
        id="book-meta",
        metadata=BookMetadata(title="Meta Test", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(cover, title, dedication, copyright_sec, ch1),
    )
    p_block = ch1_blocks[-1]
    start = p_block.text.index("colonel")
    ev = PronunciationEvidence(
        source_id=UK_SOURCE_ID,
        source_version=UK_SOURCE_VERSION,
        entry_id="en_UK.tsv.gz:1:colonel",
        sense_id=None,
        part_of_speech=None,
        dictionary_form="colonel",
        dictionary_ipa="ˈkɜːnəl",
        attribution="Wiktionary / Kaikki",
        kind="lexicon_form",
        license_id="CC-BY-SA-4.0",
        source_uri=UK_SOURCE_URI,
    )
    pa = PronunciationAssistance(
        SourceAnchor(p_block.id, start, start + len("colonel"), "colonel"),
        "colonel",
        "ˈkɜːnəl",
        "uk",
        "ph-colonel",
        ev,
    )
    results = {
        p_block.id: BlockProcessingResult(
            block_id=p_block.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Полковник тихо ждал.",
            pronunciation_assistances=(pa,),
        )
    }
    layout = build_book_layout(
        LayoutInputs(document=doc, results=results, analyses=(), concepts=(), reader_level="a2")
    )
    from dataclasses import replace as dc_replace

    layout = dc_replace(
        layout,
        who_is_who=(WhoEntry("Harry", "Гарри", ConceptType.PERSON, "Мальчик.", None, 1),),
    )
    out = tmp_path / "meta.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(out),
            block_results=results,
            layout=layout,
        )
    )
    assert verify_exported_epub(out) == ()

    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        assert "OEBPS/linguary/pronunciation-sources.json" not in names
        assert "OEBPS/linguary/pronunciation-sources.xhtml" not in names
        opf = etree.fromstring(zf.read("OEBPS/content.opf"))
        nav = etree.fromstring(zf.read("OEBPS/nav.xhtml"))
        title_doc = etree.fromstring(zf.read("OEBPS/title.xhtml"))
        ded_doc = etree.fromstring(zf.read("OEBPS/dedication.xhtml"))
        copy_doc = etree.fromstring(zf.read("OEBPS/copyright.xhtml"))
        ch1_doc = etree.fromstring(zf.read("OEBPS/ch1.xhtml"))

        # All XHTML documents carry both lang and xml:lang on <html>.
        for xhtml_name in names:
            if xhtml_name.endswith(".xhtml"):
                root = etree.fromstring(zf.read(xhtml_name))
                assert root.get("lang")
                assert root.get(xml_lang) == root.get("lang")

    # OPF: both dc:language elements, no <link rel="record"> and no pronunciation-sources manifest item.
    langs = [el.text for el in opf.iter() if el.tag.rpartition("}")[2] == "language"]
    assert langs == ["en", "ru"]
    record_links = [
        el
        for el in opf.iter()
        if el.tag.rpartition("}")[2] == "link" and el.get("rel") == "record"
    ]
    assert record_links == []
    manifest_hrefs = {
        el.get("href") for el in opf.iter() if el.tag.rpartition("}")[2] == "item"
    }
    assert "linguary/pronunciation-sources.json" not in manifest_hrefs
    assert "linguary/pronunciation-sources.xhtml" not in manifest_hrefs

    # nav.xhtml: lang="ru" xml:lang="ru" on Russian TOC items; landmarks with cover/bodymatter/backmatter, no nav.xhtml#toc.
    navs = [el for el in nav.iter() if el.tag.rpartition("}")[2] == "nav"]
    toc_nav = next(n for n in navs if "toc" in (n.get(epub_type) or "").split())
    landmarks_nav = next(n for n in navs if "landmarks" in (n.get(epub_type) or "").split())
    ru_lis = [
        li
        for li in toc_nav.iter()
        if li.tag.rpartition("}")[2] == "li" and li.get("lang") == "ru"
    ]
    assert len(ru_lis) == 3  # legend, ipa-key, who-is-who
    assert all(li.get(xml_lang) == "ru" for li in ru_lis)
    landmark_links = [a for a in landmarks_nav.iter() if a.tag.rpartition("}")[2] == "a"]
    landmark_types = {a.get(epub_type): a.get("href") for a in landmark_links}
    assert landmark_types == {
        "cover": "cover.xhtml",
        "frontmatter": "linguary/legend.xhtml",
        "bodymatter": "ch1.xhtml",
        "backmatter": "linguary/who-is-who.xhtml",
    }
    assert all("nav.xhtml#toc" not in (a.get("href") or "") for a in landmark_links)

    # lg-frontmatter-centered on title and dedication, NOT on copyright.
    title_sec = next(el for el in title_doc.iter() if el.tag.rpartition("}")[2] == "section")
    ded_sec = next(el for el in ded_doc.iter() if el.tag.rpartition("}")[2] == "section")
    copy_sec = next(el for el in copy_doc.iter() if el.tag.rpartition("}")[2] == "section")
    assert "lg-frontmatter-centered" in (title_sec.get("class") or "").split()
    assert "lg-frontmatter-centered" in (ded_sec.get("class") or "").split()
    assert "lg-frontmatter-centered" not in (copy_sec.get("class") or "").split()
    # First block of centered frontmatter gets lg-unit-compact, last does not.
    title_divs = [el for el in title_sec if el.tag.rpartition("}")[2] == "div"]
    assert "lg-unit-compact" in (title_divs[0].get("class") or "").split()
    assert "lg-unit-compact" not in (title_divs[1].get("class") or "").split()

    # In ch1: .center CSS class (never HTML align=), lg-unit-compact on headings and address run (not last).
    assert all(el.get("align") is None for el in ch1_doc.iter())
    ch1_divs = [
        el
        for el in ch1_doc.iter()
        if el.tag.rpartition("}")[2] == "div" and "lg-unit" in (el.get("class") or "").split()
    ]
    by_text = {"".join(el.itertext()).strip(): set((el.get("class") or "").split()) for el in ch1_divs}
    assert "lg-unit-compact" in by_text["CHAPTER ONE"]
    assert "lg-unit-compact" not in by_text["The Colonel"]
    assert "center" in by_text["PRIVET DRIVE"]
    assert "lg-unit-compact" in by_text["Mr. H. Potter"]
    assert "lg-unit-compact" in by_text["The Cupboard under the Stairs"]
    assert "lg-unit-compact" in by_text["4 Privet Drive"]
    assert "lg-unit-compact" not in by_text["Little Whinging"]


def test_navigation_omits_empty_landmarks_when_no_matching_roles() -> None:
    """When a book has no cover/story/backmatter sections, nav.xhtml does not emit an empty landmarks nav."""
    from linguary.adapters.epub.writer import (
        _EPUB_NAMESPACE,
        _Chapter,
        _navigation,
        _xhtml_document,
    )

    title = DocumentSection(
        id="sec-title",
        document_id="book-empty-lm",
        title="Title Page",
        order=0,
        source_resource_path="title.xhtml",
        blocks=(_block("sec-title", "b1", "Title", BlockType.HEADING, 0),),
    )
    doc = CanonicalDocument(
        id="book-empty-lm",
        metadata=BookMetadata(title="Empty Landmarks"),
        source_language="en",
        target_language="ru",
        sections=(title,),
    )
    chapters = (
        _Chapter(
            "sec-title",
            "title.xhtml",
            "Title Page",
            _xhtml_document(title="Title Page", language="en", stylesheet="linguary.css"),
        ),
    )
    nav = _navigation(chapters, document=doc)
    epub_type = f"{{{_EPUB_NAMESPACE}}}type"
    landmarks = [
        el
        for el in nav.iter()
        if el.tag.rpartition("}")[2] == "nav" and "landmarks" in (el.get(epub_type) or "").split()
    ]
    assert landmarks == []


def test_exported_epub_passes_epubcheck_usage_zero_messages(tmp_path) -> None:
    """Full exported book passes `epubcheck --usage` with 0 fatals/errors/warnings/usages."""
    import json
    from pathlib import Path
    import shutil
    import subprocess
    from dataclasses import replace as dc_replace
    import pytest
    from linguary.adapters.epub.writer import EpubExportWriter
    from linguary.adapters.pronunciation.source import (
        UK_SOURCE_ID,
        UK_SOURCE_URI,
        UK_SOURCE_VERSION,
    )
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.application.layout.who_is_who import WhoEntry
    from linguary.domain import (
        BlockProcessingResult,
        BlockTreatment,
        ConceptType,
        LearningMaterial,
    )
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    epubcheck = shutil.which("epubcheck") or (
        "/opt/homebrew/bin/epubcheck"
        if Path("/opt/homebrew/bin/epubcheck").is_file()
        else None
    )
    if epubcheck is None:
        pytest.skip("epubcheck not installed")

    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="book-ec",
        title="Chapter One",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "c1-h", "Chapter One", BlockType.HEADING, 0),
            _block("sec-ch1", "c1-p", "The colonel waited in the queue.", BlockType.PARAGRAPH, 1),
        ),
    )
    ch2_long_src = (
        "The evening wind moved steadily across the quiet courtyard while the lanterns flickered "
        "along the stone arcade and the watchman checked every bolted gate before dusk settled over "
        "the old hillside town. "
        "Meanwhile the traveller opened a weathered leather notebook beside the warm hearth and "
        "carefully copied the final directions so that no turning along the narrow coastal road "
        "would be missed at dawn."
    )
    ch2_long_tr = (
        "Вечерний ветер ровно дул через тихий двор, пока фонари мерцали вдоль каменной галереи, "
        "а сторож проверял каждые запертые ворота, прежде чем сумерки опустились на старый город "
        "на склоне холма. "
        "Тем временем путник раскрыл потёртую кожаную записную книжку у тёплого очага и аккуратно "
        "переписал последние указания, чтобы на рассвете не пропустить ни одного поворота на узкой "
        "прибрежной дороге."
    )
    ch2_verse_blocks = tuple(
        _block(
            "sec-ch2",
            f"c2-v{idx}",
            f"Stanza line number {idx}, ending softly." if idx % 4 == 0 else f"Stanza line number {idx},",
            BlockType.POEM,
            idx + 1,
        )
        for idx in range(1, 11)
    )
    ch2 = DocumentSection(
        id="sec-ch2",
        document_id="book-ec",
        title="Chapter Two",
        order=1,
        source_resource_path="ch2.xhtml",
        blocks=(
            _block("sec-ch2", "c2-h", "Chapter Two", BlockType.HEADING, 0),
            _block("sec-ch2", "c2-p", ch2_long_src, BlockType.PARAGRAPH, 1),
            *ch2_verse_blocks,
        ),
    )
    doc = CanonicalDocument(
        id="book-ec",
        metadata=BookMetadata(
            title="EPUBCheck Book",
            authors=("Author",),
            identifier="urn:uuid:12345678-1234-5678-1234-567812345678",
        ),
        source_language="en",
        target_language="ru",
        sections=(ch1, ch2),
    )
    p1 = ch1.ordered_blocks[1]
    ev = PronunciationEvidence(
        source_id=UK_SOURCE_ID,
        source_version=UK_SOURCE_VERSION,
        entry_id="en_UK.tsv.gz:1:colonel",
        sense_id=None,
        part_of_speech=None,
        dictionary_form="colonel",
        dictionary_ipa="ˈkɜːnəl",
        attribution="Wiktionary / Kaikki",
        kind="lexicon_form",
        license_id="CC-BY-SA-4.0",
        source_uri=UK_SOURCE_URI,
    )
    pa = PronunciationAssistance(
        SourceAnchor(p1.id, p1.text.index("colonel"), p1.text.index("colonel") + 7, "colonel"),
        "colonel",
        "ˈkɜːnəl",
        "uk",
        "ph-colonel",
        ev,
    )
    results = {
        p1.id: BlockProcessingResult(
            block_id=p1.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Полковник ждал в очереди.",
            pronunciation_assistances=(pa,),
        ),
        "c2-p": BlockProcessingResult(
            block_id="c2-p",
            treatment=BlockTreatment.TRANSLATE,
            translated_text=ch2_long_tr,
        ),
        **{
            vb.id: BlockProcessingResult(
                block_id=vb.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=f"Строка стиха {idx}.",
            )
            for idx, vb in enumerate(ch2_verse_blocks, 1)
        },
    }
    materials = {
        ch1.id: LearningMaterial.for_chapter(
            section_id=ch1.id,
            before_you_read=(),
            chapter_summary="The colonel waited.",
            language_notes=(),
        ),
    }
    layout = build_book_layout(
        LayoutInputs(document=doc, results=results, analyses=(), concepts=(), reader_level="a2")
    )
    layout = dc_replace(
        layout,
        who_is_who=(WhoEntry("Colonel", "Полковник", ConceptType.PERSON, "Офицер.", None, 1),),
    )
    out = tmp_path / "checked.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(out),
            block_results=results,
            learning_materials=materials,
            layout=layout,
        )
    )

    import zipfile
    from lxml import etree

    xhtml_ns = "http://www.w3.org/1999/xhtml"
    with zipfile.ZipFile(out) as archive:
        ch2_name = next(name for name in archive.namelist() if name.endswith("ch2.xhtml"))
        ch2_root = etree.fromstring(archive.read(ch2_name))
        ch2_units = [
            node
            for node in ch2_root.iter(f"{{{xhtml_ns}}}div")
            if "lg-unit" in (node.get("class") or "").split()
        ]
        c2_p_units = [node for node in ch2_units if node.get("data-block-id") == "c2-p"]
        assert len(c2_p_units) >= 2
        assert any("lg-cont" in (node.get("class") or "").split() for node in c2_p_units[1:])
        verse_units = [
            node for node in ch2_units if "lg-poem" in (node.get("class") or "").split()
        ]
        assert len(verse_units) >= 2
        expected_verse_ids = [vb.id for vb in ch2_verse_blocks]
        chunk_id_lists = [(node.get("data-block-ids") or "").split() for node in verse_units]
        assert all(ids and ids != expected_verse_ids for ids in chunk_id_lists)
        assert [bid for ids in chunk_id_lists for bid in ids] == expected_verse_ids
        assert all(node.get("data-block-id") is None for node in verse_units)

        legend_names = [name for name in archive.namelist() if "legend" in name and name.endswith(".xhtml")]
        assert legend_names
        for legend_name in legend_names:
            legend_root = etree.fromstring(archive.read(legend_name))
            for node in legend_root.iter(f"{{{xhtml_ns}}}div"):
                if "lg-unit" in (node.get("class") or "").split():
                    assert node.get("data-block-id") is None
                    assert node.get("data-block-ids") is None

    report_path = tmp_path / "epubcheck.json"
    proc = subprocess.run(
        [epubcheck, "--usage", "--json", str(report_path), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["messages"] == [], report["messages"]


def test_append_previously_normalizes_english_apostrophes() -> None:
    """`_append_previously` converts straight ASCII apostrophes inside English words to typographic `’`."""
    from linguary.domain import LearningMaterial

    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="book-prev",
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(
            _block("sec-ch1", "c1-h", "Chapter 1", BlockType.HEADING, 0),
            _block("sec-ch1", "c1-p", "Harry visited the zoo.", BlockType.PARAGRAPH, 1),
        ),
    )
    ch2 = DocumentSection(
        id="sec-ch2",
        document_id="book-prev",
        title="Chapter 2",
        order=1,
        source_resource_path="ch2.xhtml",
        blocks=(
            _block("sec-ch2", "c2-h", "Chapter 2", BlockType.HEADING, 0),
            _block("sec-ch2", "c2-p", "A letter arrived.", BlockType.PARAGRAPH, 1),
        ),
    )
    doc = CanonicalDocument(
        id="book-prev",
        metadata=BookMetadata(title="Story"),
        source_language="en",
        target_language="ru",
        sections=(ch1, ch2),
    )
    materials = {
        ch1.id: LearningMaterial.for_chapter(
            section_id=ch1.id,
            before_you_read=(),
            chapter_summary=(
                "It was Dudley's birthday and Harry didn't want to leave the Dursleys' house "
                "before heading to King's Cross with 'magic' on his mind."
            ),
            language_notes=(),
        )
    }
    rendered = _render_chapters(
        EpubWriteRequest(
            document=doc,
            target_path="unused.epub",
            learning_materials=materials,
        ),
        opaque=_OpaqueSource(None),
        warnings=_ExportWarnings(),
    )
    ch2_root = rendered[1].root
    asides = [
        el
        for el in ch2_root.iter()
        if isinstance(el.tag, str)
        and el.tag.rpartition("}")[2] == "aside"
        and el.get("class") == "linguary-previously"
    ]
    assert len(asides) == 1
    paragraph_text = "".join(
        "".join(el.itertext())
        for el in asides[0]
        if isinstance(el.tag, str) and el.tag.rpartition("}")[2] == "p"
    )
    assert "Dudley’s" in paragraph_text
    assert "didn’t" in paragraph_text
    assert "Dursleys’ house" in paragraph_text
    assert "King’s Cross" in paragraph_text
    assert "'magic'" in paragraph_text
    assert "Dudley's" not in paragraph_text
    assert "King's Cross" not in paragraph_text


def test_stylesheet_includes_grouped_ipa_key_and_omits_screen_only_rules() -> None:
    """EPUB `_STYLESHEET` defines `tr.lg-key-group th` and omits removed letter-IPA / backref rules."""
    from linguary.adapters.epub.writer import _STYLESHEET

    assert "tr.lg-key-group th" in _STYLESHEET
    assert ".lg-example-ref sup" in _STYLESHEET
    assert ".lg-example-ref-ipa" not in _STYLESHEET
    assert "a.lg-backref" not in _STYLESHEET
    assert ".lg-ipa-key-link" not in _STYLESHEET


def test_writer_sets_img_dimensions_zip_stored_media_0644_and_passes_epubcheck(
    tmp_path: Path,
) -> None:
    """MR E2: `EpubExportWriter` populates `width`/`height` on `<img>`, uses `ZIP_STORED`+`0o644<<16`, and passes EPUBCheck."""
    import io
    import json
    import shutil
    import stat
    import struct
    import subprocess
    import zipfile
    import zlib

    from lxml import etree
    from PIL import Image

    from linguary.adapters.epub.writer import EpubExportWriter, verify_exported_epub
    from linguary.domain import DocumentResource, SupportStatus

    def _png(w: int, h: int) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (40, 90, 140)).save(buf, format="PNG")
        return buf.getvalue()

    def _jpg(w: int, h: int) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (160, 100, 60)).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _webp(w: int, h: int) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (60, 160, 100)).save(buf, format="WEBP")
        return buf.getvalue()

    def _bomb_png() -> bytes:
        def _chunk(ctype: bytes, payload: bytes) -> bytes:
            body = ctype + payload
            return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", 20_000, 20_000, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")

    res_dir = tmp_path / "res"
    res_dir.mkdir()
    cover_file = res_dir / "cover.jpg"
    scene_file = res_dir / "scene.png"
    webp_file = res_dir / "detail.webp"
    svg_file = res_dir / "diagram.svg"
    bomb_file = res_dir / "bomb.png"
    cover_file.write_bytes(_jpg(640, 480))
    scene_file.write_bytes(_png(320, 200))
    webp_file.write_bytes(_webp(160, 120))
    svg_file.write_bytes(
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">'
        b'<rect width="100" height="50"/></svg>'
    )
    bomb_file.write_bytes(_bomb_png())

    doc_id = "22222222-3333-4444-8555-666666666666"
    cover_block = DocumentBlock(
        id="b-cov",
        section_id="sec-cover",
        type=BlockType.IMAGE,
        order=0,
        text="",
        attributes={"src": "images/cover.jpg", "alt": "Cover"},
        source_reference=SourceReference(resource_path="cover.xhtml", structural_path="/body/img[1]"),
    )
    cover_sec = DocumentSection(
        id="sec-cover",
        document_id=doc_id,
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(cover_block,),
    )
    ch1_blocks = (
        _block("sec-ch1", "b-h1", "Chapter 1", BlockType.HEADING, 0),
        DocumentBlock(
            id="b-png",
            section_id="sec-ch1",
            type=BlockType.IMAGE,
            order=1,
            text="",
            attributes={"src": "images/scene.png", "alt": "Scene"},
            source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/img[1]"),
        ),
        DocumentBlock(
            id="b-webp",
            section_id="sec-ch1",
            type=BlockType.IMAGE,
            order=2,
            text="",
            attributes={"src": "images/detail.webp", "alt": "Detail"},
            source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/img[2]"),
        ),
        DocumentBlock(
            id="b-svg",
            section_id="sec-ch1",
            type=BlockType.IMAGE,
            order=3,
            text="",
            attributes={"src": "images/diagram.svg", "alt": "Diagram"},
            source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/img[3]"),
        ),
        DocumentBlock(
            id="b-bomb",
            section_id="sec-ch1",
            type=BlockType.IMAGE,
            order=4,
            text="",
            attributes={"src": "images/bomb.png", "alt": "Bomb"},
            source_reference=SourceReference(resource_path="ch1.xhtml", structural_path="/body/img[4]"),
        ),
        _block("sec-ch1", "b-p1", "A short story paragraph.", BlockType.PARAGRAPH, 5),
    )
    ch1_sec = DocumentSection(
        id="sec-ch1",
        document_id=doc_id,
        title="Chapter 1",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=ch1_blocks,
    )
    base_resources = (
        DocumentResource(id="r-cov", source_path="images/cover.jpg", media_type="image/jpeg", support_status=SupportStatus.SUPPORTED),
        DocumentResource(id="r-png", source_path="images/scene.png", media_type="image/png", support_status=SupportStatus.SUPPORTED),
        DocumentResource(id="r-webp", source_path="images/detail.webp", media_type="image/webp", support_status=SupportStatus.SUPPORTED),
        DocumentResource(id="r-svg", source_path="images/diagram.svg", media_type="image/svg+xml", support_status=SupportStatus.SUPPORTED),
        DocumentResource(id="r-bomb", source_path="images/bomb.png", media_type="image/png", support_status=SupportStatus.SUPPORTED),
    )
    doc = CanonicalDocument(
        id=doc_id,
        metadata=BookMetadata(title="Image Packaging Test", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(cover_sec, ch1_sec),
        resources=base_resources,
    )

    out_with_bomb = tmp_path / "with-bomb.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(out_with_bomb),
            stored_resource_paths={
                "images/cover.jpg": str(cover_file),
                "images/scene.png": str(scene_file),
                "images/detail.webp": str(webp_file),
                "images/diagram.svg": str(svg_file),
                "images/bomb.png": str(bomb_file),
            },
        )
    )
    assert stat.S_IMODE(out_with_bomb.stat().st_mode) == 0o644
    assert verify_exported_epub(out_with_bomb) == ()

    with zipfile.ZipFile(out_with_bomb, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert infos[0].external_attr == (0o644 << 16)

        by_name = {info.filename: info for info in infos}
        for media in (
            "OEBPS/images/cover.jpg",
            "OEBPS/images/scene.png",
            "OEBPS/images/detail.webp",
            "OEBPS/images/bomb.png",
        ):
            assert by_name[media].compress_type == zipfile.ZIP_STORED
            assert by_name[media].external_attr == (0o644 << 16)

        for text_entry in (
            "META-INF/container.xml",
            "OEBPS/content.opf",
            "OEBPS/nav.xhtml",
            "OEBPS/linguary.css",
            "OEBPS/cover.xhtml",
            "OEBPS/ch1.xhtml",
            "OEBPS/images/diagram.svg",
        ):
            assert by_name[text_entry].compress_type == zipfile.ZIP_DEFLATED
            assert by_name[text_entry].external_attr == (0o644 << 16)

        imgs_by_src: dict[str, tuple[str | None, str | None]] = {}
        for xhtml_name in ("OEBPS/cover.xhtml", "OEBPS/ch1.xhtml"):
            root = etree.fromstring(zf.read(xhtml_name))
            for el in root.iter():
                if isinstance(el.tag, str) and el.tag.rpartition("}")[2] == "img":
                    imgs_by_src[el.get("src") or ""] = (el.get("width"), el.get("height"))

        assert imgs_by_src["images/cover.jpg"] == ("640", "480")
        assert imgs_by_src["images/scene.png"] == ("320", "200")
        assert imgs_by_src["images/detail.webp"] == ("160", "120")
        assert imgs_by_src["images/diagram.svg"] == (None, None)
        assert imgs_by_src["images/bomb.png"] == (None, None)

    # Clean book (without synthetic header-only bomb PNG) passes EPUBCheck --usage with 0/0/0/0
    clean_ch1 = DocumentSection(
        id="sec-ch1",
        document_id=doc_id,
        title="Chapter 1",
        order=1,
        source_resource_path="ch1.xhtml",
        blocks=tuple(b for b in ch1_blocks if b.id != "b-bomb"),
    )
    clean_doc = CanonicalDocument(
        id=doc_id,
        metadata=BookMetadata(title="Image Packaging Test", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(cover_sec, clean_ch1),
        resources=tuple(r for r in base_resources if r.id != "r-bomb"),
    )
    out_clean = tmp_path / "clean.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=clean_doc,
            target_path=str(out_clean),
            stored_resource_paths={
                "images/cover.jpg": str(cover_file),
                "images/scene.png": str(scene_file),
                "images/detail.webp": str(webp_file),
                "images/diagram.svg": str(svg_file),
            },
        )
    )
    epubcheck = shutil.which("epubcheck") or (
        "/opt/homebrew/bin/epubcheck"
        if Path("/opt/homebrew/bin/epubcheck").is_file()
        else None
    )
    if epubcheck is not None:
        report_path = tmp_path / "epubcheck.json"
        proc = subprocess.run(
            [epubcheck, "--usage", "--json", str(report_path), str(out_clean)],
            capture_output=True,
            text=True,
            check=False,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checker = report["checker"]
        assert (
            checker["nFatal"],
            checker["nError"],
            checker["nWarning"],
            checker["nUsage"],
        ) == (0, 0, 0, 0), f"epubcheck messages: {report.get('messages')}\nstderr: {proc.stderr}"


def test_resolve_references_preserves_existing_dimensions_and_completes_single_axis() -> None:
    """`_resolve_references` keeps explicit width+height, fills missing pairs, and scales a single axis."""
    import io

    from lxml import etree
    from PIL import Image

    from linguary.adapters.epub.writer import _Chapter, _resolve_references

    buf = io.BytesIO()
    Image.new("RGB", (400, 200), (10, 20, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    root = etree.fromstring(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<img id="i1" src="images/a.png" alt="both missing"/>'
        '<img id="i2" src="images/a.png" width="120" height="80" alt="both present"/>'
        '<img id="i3" src="images/a.png" width="100" alt="width only"/>'
        '<img id="i4" src="images/a.png" height="50" alt="height only"/>'
        '<img id="i5" src="images/a.png" width="100%" alt="non-numeric width"/>'
        "</body></html>"
    )
    chapter = _Chapter(section_id="sec-1", href="ch1.xhtml", title="Ch 1", root=root)
    warnings = _ExportWarnings()
    _resolve_references(
        (chapter,),
        known_files={"ch1.xhtml", "images/a.png"},
        warnings=warnings,
        payloads={"images/a.png": png_bytes},
    )

    by_id = {
        el.get("id"): (el.get("width"), el.get("height"))
        for el in root.iter()
        if isinstance(el.tag, str) and el.tag.rpartition("}")[2] == "img"
    }
    assert by_id == {
        "i1": ("400", "200"),
        "i2": ("120", "80"),
        "i3": ("100", "50"),
        "i4": ("100", "50"),
        "i5": ("100%", None),
    }




