"""Unit tests for `SectionRole`, `section_role`, `is_non_story_section` and `is_front_matter`."""

from __future__ import annotations

from linguary.domain.document import (
    BlockType,
    BookMetadata,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    SectionRole,
    SourceReference,
    is_front_matter,
    is_non_story_section,
    section_role,
)


def _block(
    section_id: str,
    block_id: str,
    text: str,
    block_type: BlockType = BlockType.PARAGRAPH,
    order: int = 0,
    *,
    resource_path: str = "sec.xhtml",
    attributes: dict[str, str] | None = None,
) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id=section_id,
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference(resource_path, f"/html/body/p[{order + 1}]"),
        attributes=attributes or {},
    )


def _section(
    section_id: str,
    title: str,
    order: int,
    resource_path: str,
    paragraphs: tuple[str, ...] = (),
    *,
    heading: str | None = None,
    has_image: bool = False,
    doc_id: str = "book-1",
) -> DocumentSection:
    blocks: list[DocumentBlock] = []
    idx = 0
    if heading is not None:
        blocks.append(
            _block(
                section_id,
                f"{section_id}-h",
                heading,
                BlockType.HEADING,
                idx,
                resource_path=resource_path,
            )
        )
        idx += 1
    if has_image:
        blocks.append(
            _block(
                section_id,
                f"{section_id}-img",
                "",
                BlockType.IMAGE,
                idx,
                resource_path=resource_path,
                attributes={"src": "images/pic.jpg"},
            )
        )
        idx += 1
    for text in paragraphs:
        blocks.append(
            _block(
                section_id,
                f"{section_id}-p{idx}",
                text,
                BlockType.PARAGRAPH,
                idx,
                resource_path=resource_path,
            )
        )
        idx += 1
    return DocumentSection(
        id=section_id,
        document_id=doc_id,
        title=title,
        order=order,
        source_resource_path=resource_path,
        blocks=tuple(blocks),
    )


def _story_chapter(section_id: str, title: str, order: int, resource_path: str) -> DocumentSection:
    return _section(
        section_id,
        title,
        order,
        resource_path,
        (
            "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that they were normal.",
            "They were the last people you would expect to be involved in anything strange or mysterious.",
            "Mr Dursley was the director of a firm called Grunnings, which made drills.",
        ),
        heading=title,
    )


def _doc(*sections: DocumentSection, title: str = "Harry Potter and the Philosopher's Stone") -> CanonicalDocument:
    return CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title=title),
        source_language="en",
        target_language="ru",
        sections=sections,
    )


def test_hp1_full_structure_roles_backmatter_promo_and_preview_excerpt() -> None:
    """Classifies cover, front matter, leading/trailing promos, story chapters, back matter and HP2 teaser."""
    cover = _section("sec-cover", "Cover", 0, "cover.xhtml", has_image=True)
    title_page = _section("sec-title", "Title Page", 1, "title.xhtml", ("J.K. Rowling",), heading="Title Page")
    copyright_front = _section(
        "sec-copy-front",
        "Copyright",
        2,
        "copyright.xhtml",
        ("Copyright © J.K. Rowling 1997. All rights reserved. ISBN 978-1-78110-021-9.",),
        heading="Copyright",
    )
    leading_promo = _section(
        "sec-promo-front",
        "Pottermore.com",
        3,
        "pottermore_front.xhtml",
        (
            "by J.K. Rowling",
            "The unique online experience built around the Harry Potter books.",
            "Visit pottermore.com",
        ),
    )
    ch1 = _story_chapter("sec-ch1", "Chapter One: The Boy Who Lived", 4, "ch01.xhtml")
    ch2 = _story_chapter("sec-ch2", "Chapter Two: The Vanishing Glass", 5, "ch02.xhtml")
    ch3 = _story_chapter("sec-ch3", "Chapter Three: The Letters from No One", 6, "ch03.xhtml")
    also_by = _section(
        "sec-also-by",
        "Also By J.K. Rowling",
        7,
        "also_by.xhtml",
        (
            "Harry Potter and the Chamber of Secrets",
            "Harry Potter and the Prisoner of Azkaban",
        ),
        heading="Also By J.K. Rowling",
    )
    about_author = _section(
        "sec-author",
        "About the Author",
        8,
        "about_author.xhtml",
        (
            "J.K. Rowling is the author of the Harry Potter series. Visit jkrowling.com for news.",
        ),
        heading="About the Author",
    )
    trailing_promo = _section(
        "sec-promo-back",
        "Pottermore.com",
        9,
        "pottermore_back.xhtml",
        ("Discover even more about the Wizarding World at pottermore.com.",),
    )
    hp2_cover = _section("sec-hp2-cover", "Cover", 10, "hp2_cover.xhtml", has_image=True)
    hp2_title = _section(
        "sec-hp2-title",
        "Title Page",
        11,
        "hp2_title.xhtml",
        ("Harry Potter and the Chamber of Secrets",),
        heading="Title Page",
    )
    hp2_ch1 = _story_chapter("sec-hp2-ch1", "Chapter One: The Worst Birthday", 12, "hp2_ch01.xhtml")
    hp2_ch2 = _story_chapter("sec-hp2-ch2", "Chapter Two: Dobby's Warning", 13, "hp2_ch02.xhtml")

    doc = _doc(
        cover,
        title_page,
        copyright_front,
        leading_promo,
        ch1,
        ch2,
        ch3,
        also_by,
        about_author,
        trailing_promo,
        hp2_cover,
        hp2_title,
        hp2_ch1,
        hp2_ch2,
    )

    assert doc.section_role(cover) is SectionRole.COVER
    assert doc.section_role(title_page) is SectionRole.FRONT_MATTER
    assert doc.section_role(copyright_front) is SectionRole.FRONT_MATTER
    assert doc.section_role(leading_promo) is SectionRole.PROMO_INSERT
    assert doc.section_role(ch1) is SectionRole.STORY_CHAPTER
    assert doc.section_role(ch2) is SectionRole.STORY_CHAPTER
    assert doc.section_role(ch3) is SectionRole.STORY_CHAPTER
    assert doc.section_role(also_by) is SectionRole.BACK_MATTER
    assert doc.section_role(about_author) is SectionRole.BACK_MATTER
    assert doc.section_role(trailing_promo) is SectionRole.PROMO_INSERT
    assert doc.section_role(hp2_cover) is SectionRole.PREVIEW_EXCERPT
    assert doc.section_role(hp2_title) is SectionRole.PREVIEW_EXCERPT
    assert doc.section_role(hp2_ch1) is SectionRole.PREVIEW_EXCERPT
    assert doc.section_role(hp2_ch2) is SectionRole.PREVIEW_EXCERPT

    # Backwards compatibility for leading promo and is_non_story_section
    assert doc.is_front_matter(leading_promo) is True
    assert is_front_matter(leading_promo, doc) is True
    assert doc.is_front_matter(trailing_promo) is False
    assert doc.is_front_matter(also_by) is False
    assert doc.is_front_matter(hp2_ch1) is False

    for non_story in (
        cover,
        title_page,
        copyright_front,
        leading_promo,
        also_by,
        about_author,
        trailing_promo,
        hp2_cover,
        hp2_title,
        hp2_ch1,
        hp2_ch2,
    ):
        assert doc.is_non_story_section(non_story) is True
        assert is_non_story_section(non_story, doc) is True

    for story in (ch1, ch2, ch3):
        assert doc.is_non_story_section(story) is False
        assert is_non_story_section(story, doc) is False


def test_trailing_copyright_and_contents_with_zero_following_chapters_stay_back_matter() -> None:
    """Trailing Copyright/Contents with 0 story chapters after them are BACK_MATTER, not PREVIEW_EXCERPT."""
    copyright_front = _section(
        "sec-copy-front",
        "Copyright",
        0,
        "copyright.xhtml",
        ("Copyright © 2020 Author. All rights reserved.",),
        heading="Copyright",
    )
    ch1 = _story_chapter("sec-ch1", "Chapter One", 1, "ch01.xhtml")
    ch2 = _story_chapter("sec-ch2", "Chapter Two", 2, "ch02.xhtml")
    trailing_copyright = _section(
        "sec-copy-back",
        "Copyright",
        3,
        "copyright_end.xhtml",
        ("Copyright © 2020 Publisher. ISBN 978-0-00-000000-0.",),
        heading="Copyright",
    )
    trailing_contents = _section(
        "sec-toc-back",
        "Contents",
        4,
        "contents_end.xhtml",
        ("Chapter One", "Chapter Two"),
        heading="Contents",
    )

    doc = _doc(copyright_front, ch1, ch2, trailing_copyright, trailing_contents)

    assert doc.section_role(trailing_copyright) is SectionRole.BACK_MATTER
    assert doc.section_role(trailing_contents) is SectionRole.BACK_MATTER
    assert doc.is_non_story_section(trailing_copyright) is True
    assert doc.is_non_story_section(trailing_contents) is True


def test_omnibus_with_four_or_more_chapters_in_second_book_keeps_all_story_chapters() -> None:
    """An omnibus with >= 4 story chapters after the second book's cover/title is never cut as PREVIEW_EXCERPT."""
    cover1 = _section("sec-c1", "Cover", 0, "cover1.xhtml", has_image=True)
    ch1_1 = _story_chapter("sec-b1-1", "Chapter 1", 1, "b1_ch1.xhtml")
    ch1_2 = _story_chapter("sec-b1-2", "Chapter 2", 2, "b1_ch2.xhtml")
    cover2 = _section("sec-c2", "Cover", 3, "cover2.xhtml", has_image=True)
    title2 = _section("sec-t2", "Title Page", 4, "title2.xhtml", ("Book Two",), heading="Title Page")
    ch2_1 = _story_chapter("sec-b2-1", "Chapter 1", 5, "b2_ch1.xhtml")
    ch2_2 = _story_chapter("sec-b2-2", "Chapter 2", 6, "b2_ch2.xhtml")
    ch2_3 = _story_chapter("sec-b2-3", "Chapter 3", 7, "b2_ch3.xhtml")
    ch2_4 = _story_chapter("sec-b2-4", "Chapter 4", 8, "b2_ch4.xhtml")

    doc = _doc(cover1, ch1_1, ch1_2, cover2, title2, ch2_1, ch2_2, ch2_3, ch2_4, title="Complete Omnibus")

    for chapter in (ch1_1, ch1_2, ch2_1, ch2_2, ch2_3, ch2_4):
        assert doc.section_role(chapter) is SectionRole.STORY_CHAPTER
        assert doc.is_non_story_section(chapter) is False
    assert doc.section_role(cover2) is SectionRole.COVER
    assert doc.section_role(title2) is SectionRole.FRONT_MATTER


def test_anthology_with_multiple_internal_intro_clusters_is_protected() -> None:
    """An anthology where each story has its own title + dedication (>= 2 internal clusters) keeps all stories."""
    cover = _section("sec-cover", "Cover", 0, "cover.xhtml", has_image=True)
    s1_ch = _story_chapter("sec-s1", "Chapter 1: First Tale", 1, "s1.xhtml")
    s2_title = _section("sec-s2-t", "Title Page", 2, "s2_title.xhtml", ("Second Tale",), heading="Title Page")
    s2_ded = _section("sec-s2-d", "Dedication", 3, "s2_dedication.xhtml", ("For Alice.",))
    s2_ch = _story_chapter("sec-s2", "Chapter 1: Second Tale", 4, "s2.xhtml")
    s3_title = _section("sec-s3-t", "Title Page", 5, "s3_title.xhtml", ("Third Tale",), heading="Title Page")
    s3_ded = _section("sec-s3-d", "Dedication", 6, "s3_dedication.xhtml", ("For Bob.",))
    s3_ch = _story_chapter("sec-s3", "Chapter 1: Third Tale", 7, "s3.xhtml")

    doc = _doc(cover, s1_ch, s2_title, s2_ded, s2_ch, s3_title, s3_ded, s3_ch, title="Collected Stories")

    assert doc.section_role(s1_ch) is SectionRole.STORY_CHAPTER
    assert doc.section_role(s2_ch) is SectionRole.STORY_CHAPTER
    assert doc.section_role(s3_ch) is SectionRole.STORY_CHAPTER


def test_short_letter_with_url_in_middle_of_novel_stays_story_chapter() -> None:
    """A short in-universe letter containing a URL between chapters must NOT be classified as PROMO_INSERT."""
    ch1 = _story_chapter("sec-ch1", "Chapter 1", 0, "ch01.xhtml")
    letter = _section(
        "sec-letter",
        "A Note Found in the Drawer",
        1,
        "letter.xhtml",
        (
            "Dear Elena, please check https://archive.example.org/maps before Friday.",
            "Do not tell your brother where the key is hidden.",
        ),
        heading="A Note Found in the Drawer",
    )
    ch2 = _story_chapter("sec-ch2", "Chapter 2", 2, "ch02.xhtml")

    doc = _doc(ch1, letter, ch2, title="Mystery Novel")

    assert doc.section_role(letter) is SectionRole.STORY_CHAPTER
    assert doc.is_non_story_section(letter) is False


def test_mid_book_plate_illustration_does_not_turn_final_chapters_into_preview() -> None:
    """An image-only illustration plate before the final two chapters must not trigger PREVIEW_EXCERPT."""
    ch1 = _story_chapter("sec-ch1", "Chapter 1", 0, "ch01.xhtml")
    ch2 = _story_chapter("sec-ch2", "Chapter 2", 1, "ch02.xhtml")
    plate = _section("sec-plate", "Illustration", 2, "plate03.xhtml", has_image=True)
    ch3 = _story_chapter("sec-ch3", "Chapter 3", 3, "ch03.xhtml")
    ch4 = _story_chapter("sec-ch4", "Chapter 4", 4, "ch04.xhtml")

    doc = _doc(ch1, ch2, plate, ch3, ch4, title="Illustrated Novel")

    assert doc.section_role(ch3) is SectionRole.STORY_CHAPTER
    assert doc.section_role(ch4) is SectionRole.STORY_CHAPTER


def test_notes_section_is_not_non_story_section() -> None:
    """A notes-only section gets SectionRole.NOTES and is NOT a non-story section."""
    ch1 = _story_chapter("sec-ch1", "Chapter 1", 0, "ch01.xhtml")
    notes = DocumentSection(
        id="sec-notes",
        document_id="book-1",
        title="Notes",
        order=1,
        source_resource_path="notes.xhtml",
        blocks=(
            _block("sec-notes", "n1", "Footnote text.", BlockType.FOOTNOTE, 0, resource_path="notes.xhtml"),
        ),
    )
    doc = _doc(ch1, notes)

    assert section_role(notes, doc) is SectionRole.NOTES
    assert doc.is_non_story_section(notes) is False
    assert doc.is_front_matter(notes) is False


def test_short_headingless_boundary_epigraph_or_note_with_visit_discover_is_not_promo_insert() -> None:
    """Short headingless boundary epigraphs/notes containing 'discover'/'visit'/'shop' are preserved, not PROMO_INSERT."""
    epigraph = _section(
        "sec-epigraph",
        "",
        0,
        "intro01.xhtml",
        ("To all who seek to discover what lies beyond the veil.",),
    )
    ch1 = _story_chapter("sec-ch1", "Chapter One", 1, "ch01.xhtml")
    ch2 = _story_chapter("sec-ch2", "Chapter Two", 2, "ch02.xhtml")
    postscript = _section(
        "sec-postscript",
        "",
        3,
        "after01.xhtml",
        (
            "We went back to visit the old shop one last time before winter came.",
            "The bell above the door still rang the same way.",
            "Nothing else in the street had changed.",
        ),
    )
    doc = _doc(epigraph, ch1, ch2, postscript, title="Quiet Novel")

    assert doc.section_role(epigraph) is SectionRole.FRONT_MATTER
    assert doc.section_role(epigraph) is not SectionRole.PROMO_INSERT
    assert doc.section_role(postscript) is SectionRole.STORY_CHAPTER
    assert doc.section_role(postscript) is not SectionRole.PROMO_INSERT


def test_canonical_document_caches_section_role_classification(monkeypatch) -> None:
    """Calling section_role/is_non_story_section/is_front_matter repeatedly classifies the document once."""
    from dataclasses import replace

    import linguary.domain.document as doc_mod

    cover = _section("sec-cover", "Cover", 0, "cover.xhtml", has_image=True)
    ch1 = _story_chapter("sec-ch1", "Chapter One", 1, "ch01.xhtml")
    ch2 = _story_chapter("sec-ch2", "Chapter Two", 2, "ch02.xhtml")
    doc = _doc(cover, ch1, ch2)

    calls = 0
    original = doc_mod._classify_document_sections

    def _counting(document: CanonicalDocument) -> dict[str, SectionRole]:
        nonlocal calls
        calls += 1
        return original(document)

    monkeypatch.setattr(doc_mod, "_classify_document_sections", _counting)

    for sec in (cover, ch1, ch2):
        _ = doc.section_role(sec)
        _ = doc.is_non_story_section(sec)
        _ = doc.is_front_matter(sec)
        _ = section_role(sec, doc)
        _ = is_non_story_section(sec, doc)
        _ = is_front_matter(sec, doc)

    assert calls == 1

    # Replacing sections creates a new CanonicalDocument with a fresh cache.
    doc2 = replace(doc, sections=(ch1, ch2))
    assert doc2.section_role(ch1) is SectionRole.STORY_CHAPTER
    assert calls == 2
