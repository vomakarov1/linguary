"""EPUB export: chapter structure in full mode (P2.T5).

Full mode relies on data generated during phase 3, so processing results and learning
materials are assembled manually here: LLM does not participate in EPUB generation
and must not participate (PRD § 20).
"""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

import pytest
from epub_builder import build_epub, xhtml_document
from lxml import etree
from export_pipeline import documents_of, elements, package_of, run_export, spine_hrefs

from linguary.adapters.epub import (
    EbookLibEpubReader,
    EpubExportWriter,
    FilesystemEpubResourceStore,
)
from linguary.application.ports.epub import (
    EpubReadRequest,
    EpubWriteRequest,
    StoreResourcesRequest,
)
from linguary.domain import (
    BeforeYouReadEntry,
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    CanonicalDocument,
    DocumentBlock,
    GlossaryHint,
    LanguageNote,
    LearningMaterial,
)
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.learning import FragmentAssistance

_SUMMARY = "Wren reaches Duskmere and learns that the marsh lights mislead travellers."


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A book with two chapters: three paragraphs with an original footnote and continuation."""
    return build_epub(
        tmp_path / "source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                "<p>Wren Calder had walked for three days.</p>"
                "<p>The cart driver spoke of marsh lights.</p>"
                "<p>Wren walked on regardless.</p>"
                '<aside epub:type="footnote" id="fn1"><p>A starglass is a lens.</p></aside>'
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1><p>The town appeared at dusk.</p>"
            ),
        },
        toc=[("chapter1.xhtml", "Chapter One"), ("chapter2.xhtml", "Chapter Two")],
    )


def paragraphs_of(document: CanonicalDocument, section_index: int) -> tuple[DocumentBlock, ...]:
    """Text paragraphs of the chapter in reading order."""
    section = document.ordered_sections[section_index]
    return tuple(
        block for block in section.ordered_blocks if block.type is BlockType.PARAGRAPH
    )


def outline(root) -> list[tuple[str, str]]:
    """Chapter contents represented as a sequence of (tag, class) pairs."""
    chapter = next(iter(elements(root, "section")))
    return [
        (element.tag.rpartition("}")[2], element.get("class", ""))
        for element in chapter
    ]


def _front_matter_slots(path: Path, filename: str) -> tuple[bool, bool, bool, bool]:
    """Whether `filename` is in the archive, the spine, nav.xhtml, and toc.ncx.

    The exporter does not emit a legacy NCX. A missing `toc.ncx` does not list
    the file; when one is present, its text decides.
    """
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        nav = archive.read("OEBPS/nav.xhtml").decode("utf-8")
        ncx = "\n".join(
            archive.read(name).decode("utf-8")
            for name in names
            if name.endswith("toc.ncx")
        )
    spine = spine_hrefs(path)
    return (
        any(name.endswith(filename) for name in names),
        any(href.endswith(filename) for href in spine),
        filename in nav,
        filename in ncx,
    )


def _expect_front_matter_file(path: Path, filename: str, *, listed: bool) -> None:
    """`listed` files stay in the archive, spine, and nav. NCX agrees when it exists."""
    archive, spine, nav, in_ncx = _front_matter_slots(path, filename)
    assert (archive, spine, nav) == (listed, listed, listed)
    with zipfile.ZipFile(path) as zip_archive:
        has_ncx = any(name.endswith("toc.ncx") for name in zip_archive.namelist())
    if has_ncx:
        assert in_ncx is listed
    else:
        assert in_ncx is False


def _write_without_layout(
    source: Path,
    tmp_path: Path,
    book_id: str,
    results: Mapping[str, BlockProcessingResult],
    materials: Mapping[str, LearningMaterial],
) -> Path:
    """Export the same results with `layout=None`, so front matter stays in the book."""
    imported = EbookLibEpubReader().read(
        EpubReadRequest(book_id=book_id, source_path=str(source), target_language="ru")
    )
    stored = FilesystemEpubResourceStore(root=tmp_path / "storage").store(
        StoreResourcesRequest(
            book_id=book_id, source_path=str(source), document=imported.document
        )
    )
    target = tmp_path / f"{book_id}-export.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=imported.document,
            target_path=str(target),
            stored_resource_paths=stored.paths,
            source_epub_path=str(source),
            block_results=dict(results),
            learning_materials=materials,
            layout=None,
        )
    )
    return target


def _plain(node) -> str:
    """Element text without marker digits."""
    chunks: list[str] = []

    def walk(element) -> None:
        if element.tag.rpartition("}")[2] == "sup":
            return
        if element.text:
            chunks.append(element.text)
        for child in element:
            walk(child)
            if child.tail:
                chunks.append(child.tail)

    walk(node)
    return "".join(chunks)


def export_with_results(
    source: Path, tmp_path: Path, *, chapter_summary: str = _SUMMARY
) -> tuple[Path, CanonicalDocument]:
    """Builds a book with all help layers for the first chapter.

    Block and section IDs are derived from the book ID, so both builds run under the
    same `book_id`, otherwise processing results would fail to match their blocks.
    """
    dry = run_export(source, tmp_path=tmp_path / "dry", book_id="book-1")
    document = dry.imported.document
    first, second, third = paragraphs_of(document, 0)
    results: Mapping[str, BlockProcessingResult] = {
        first.id: BlockProcessingResult(
            block_id=first.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Рен Колдер шла три дня.",
            language_notes=(
                LanguageNote(
                    id="note-1",
                    block_id=first.id,
                    original_excerpt="had walked for three days",
                    note="Past perfect подчёркивает, что путь уже позади.",
                ),
            ),
        ),
        second.id: BlockProcessingResult(
            block_id=second.id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint(
                    original="marsh lights",
                    translation="болотные огни",
                    note="блуждающие огни на болоте",
                ),
            ),
        ),
        third.id: BlockProcessingResult(
            block_id=third.id, treatment=BlockTreatment.READ_AS_IS
        ),
    }
    materials = {
        document.ordered_sections[0].id: LearningMaterial.for_chapter(
            section_id=document.ordered_sections[0].id,
            before_you_read=(
                BeforeYouReadEntry(
                    expression="to walk on regardless",
                    explanation="идти дальше, несмотря ни на что",
                ),
            ),
            chapter_summary=chapter_summary,
            language_notes=results[first.id].language_notes,
        ),
        document.ordered_sections[1].id: LearningMaterial.for_chapter(
            section_id=document.ordered_sections[1].id,
            before_you_read=(),
            chapter_summary="",
            language_notes=(),
        ),
    }
    run = run_export(
        source,
        tmp_path=tmp_path / "full",
        book_id="book-1",
        block_results=results,
        learning_materials=materials,
    )
    return run.path, document


def test_chapter_follows_the_order_required_by_the_specification(
    source: Path, tmp_path: Path
) -> None:
    """Chapter follows PRD § 20: original, translation or hints, then notes."""
    path, _ = export_with_results(source, tmp_path)
    chapter = documents_of(path)["OEBPS/chapter1.xhtml"]

    assert outline(chapter) == [
        ("div", "lg-unit lg-end"),
        ("div", "lg-unit lg-end"),
        ("div", "lg-unit lg-end"),
        ("div", "lg-unit lg-end"),
        ("aside", ""),
    ]
    # No analysis puts `before_you_read` on the layout, so the card is omitted.
    assert not [
        element for element in elements(chapter, "section") if element.get("class") == "lg-front"
    ]
    assert "Before You Read" not in "".join(chapter.itertext())
    units = [element for element in next(iter(elements(chapter, "section"))) if element.tag.rpartition("}")[2] == "div"]
    heading, first, second, third = units
    assert [child.tag.rpartition("}")[2] for child in heading] == ["h1"]
    assert heading[0].get("class") is None
    assert heading[0].text == "Chapter One"
    assert [child.get("class") for child in first] == ["lg-src", "lg-tr", "lg-notes"]
    assert [child.get("class") for child in second] == ["lg-src", "lg-notes"]
    assert [child.get("class") for child in third] == ["lg-src"]
    assert "Past perfect подчёркивает, что путь уже позади." in "".join(first.itertext())
    assert "marsh lights" in "".join(second.itertext())
    assert "болотные огни" in "".join(second.itertext())


def test_first_chapter_has_no_previously_section(source: Path, tmp_path: Path) -> None:
    """Before the first chapter, there is no previously section: no prior chapter exists."""
    path, _ = export_with_results(source, tmp_path)
    chapter = documents_of(path)["OEBPS/chapter1.xhtml"]

    assert "linguary-previously" not in [class_ for _, class_ in outline(chapter)]
    assert not any(
        element.get("class") == "linguary-previously" for element in elements(chapter, "aside")
    )


def test_second_chapter_opens_with_the_summary_of_the_first(
    source: Path, tmp_path: Path
) -> None:
    """Chapter puts leading headings before lg-front containing aside.linguary-previously (PRD § 19.2)."""
    path, _ = export_with_results(source, tmp_path)
    chapter = documents_of(path)["OEBPS/chapter2.xhtml"]
    previously = next(
        element
        for element in elements(chapter, "aside")
        if element.get("class") == "linguary-previously"
    )

    assert outline(chapter)[0] == ("div", "lg-unit lg-end")
    assert outline(chapter)[1] == ("section", "lg-front")
    front = next(
        element for element in elements(chapter, "section") if element.get("class") == "lg-front"
    )
    assert front[0].tag.rpartition("}")[2] == "aside"
    assert front[0].get("class") == "linguary-previously"
    assert next(iter(elements(previously, "h2"))).text == "Previously in Chapter One"
    assert next(iter(elements(previously, "p"))).text == _SUMMARY


def test_previously_styles_russian_parallel_summary_paragraph(
    source: Path, tmp_path: Path
) -> None:
    russian_summary = "Врен добирается до Даскмера и узнаёт, что болотные огни сбивают путников с пути."
    path, _ = export_with_results(
        source, tmp_path, chapter_summary=f"{_SUMMARY}\n\n{russian_summary}"
    )
    chapter = documents_of(path)["OEBPS/chapter2.xhtml"]
    previously = next(
        element
        for element in elements(chapter, "aside")
        if element.get("class") == "linguary-previously"
    )
    paragraphs = tuple(elements(previously, "p"))

    assert [paragraph.text for paragraph in paragraphs] == [_SUMMARY, russian_summary]
    assert paragraphs[0].get("class") is None
    assert paragraphs[1].get("class") == "linguary-summary-translation"
    assert paragraphs[1].get("lang") == "ru"
    with zipfile.ZipFile(path) as archive:
        stylesheet = archive.read("OEBPS/linguary.css").decode("utf-8")
    assert ".linguary-summary-translation" in stylesheet


def test_language_note_identifiers_do_not_touch_original_footnotes(
    source: Path, tmp_path: Path
) -> None:
    """Notes live in their own namespace `ln-{section_key}-{nnn}` (PRD § 19.3)."""
    path, _ = export_with_results(source, tmp_path)
    chapter = documents_of(path)["OEBPS/chapter1.xhtml"]
    notes = [
        element
        for element in elements(chapter, "li")
        if "Past perfect подчёркивает, что путь уже позади." in "".join(element.itertext())
    ]
    footnotes = [
        element.get("id")
        for element in elements(chapter, "aside")
        if element.get("{http://www.idpf.org/2007/ops}type") == "footnote"
    ]

    assert [element.get("id") for element in notes] == ["ln-ch01-001"]
    assert footnotes == ["fn1"]


def test_translation_carries_the_target_language(source: Path, tmp_path: Path) -> None:
    """Translation has target language attribute: reader does not treat it as original."""
    path, _ = export_with_results(source, tmp_path)
    chapter = documents_of(path)["OEBPS/chapter1.xhtml"]
    translation = next(
        element
        for element in elements(chapter, "p")
        if element.get("class") == "lg-tr"
    )

    assert translation.get("lang") == "ru"
    assert translation.text == "Рен Колдер шла три дня."


def test_help_layers_have_their_own_stylesheet(source: Path, tmp_path: Path) -> None:
    """Styling of help layers is isolated in a separate book stylesheet (PRD § 20)."""
    path, _ = export_with_results(source, tmp_path)

    with zipfile.ZipFile(path) as archive:
        stylesheet = archive.read("OEBPS/linguary.css").decode("utf-8")

    assert ".lg-tr" in stylesheet
    assert ".lg-notes" in stylesheet
    assert ".lg-unit" in stylesheet


def test_glossary_hints_keep_original_and_translation(
    source: Path, tmp_path: Path
) -> None:
    """Glossary hint displays both the original phrase and its translation."""
    path, _ = export_with_results(source, tmp_path)
    chapter = documents_of(path)["OEBPS/chapter1.xhtml"]
    item = next(
        element
        for element in elements(chapter, "li")
        if any(
            child.get("class") == "lg-term" and child.text == "marsh lights"
            for child in elements(element, "span")
        )
    )
    text = "".join(item.itertext())

    assert "marsh lights" in text
    assert "болотные огни" in text
    assert "блуждающие огни на болоте" in text


def test_help_for_list_items_stays_inside_the_list_item(tmp_path: Path) -> None:
    """Hints for list items stay inside `li`: XHTML disallows sibling placement."""
    source = build_epub(
        tmp_path / "source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                "<ul>"
                "<li>a brass pocket compass that pointed roughly north</li>"
                "<li>a heel of dried bread wrapped in cloth</li>"
                "</ul>"
            )
        },
        toc=[("chapter1.xhtml", "Chapter One")],
    )
    dry = run_export(source, tmp_path=tmp_path / "dry", book_id="book-1")
    section = dry.imported.document.ordered_sections[0]
    first, _second = (
        block
        for block in section.ordered_blocks
        if block.type is BlockType.LIST_ITEM
    )
    results: Mapping[str, BlockProcessingResult] = {
        first.id: BlockProcessingResult(
            block_id=first.id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint(
                    original="pointed roughly north",
                    translation="указывал примерно на север",
                    note="ироничная оговорка о ненадёжном компасе",
                ),
            ),
            language_notes=(
                LanguageNote(
                    id="note-1",
                    block_id=first.id,
                    original_excerpt="roughly north",
                    note="Roughly подчёркивает приблизительность.",
                ),
            ),
        )
    }
    run = run_export(
        source,
        tmp_path=tmp_path / "full",
        book_id="book-1",
        block_results=results,
        learning_materials={
            section.id: LearningMaterial.for_chapter(
                section_id=section.id,
                before_you_read=(),
                chapter_summary="",
                language_notes=results[first.id].language_notes,
            )
        },
    )
    chapter = documents_of(run.path)["OEBPS/chapter1.xhtml"]
    original_list = next(
        element for element in elements(chapter, "ul") if element.get("class") is None
    )
    first_item = next(iter(elements(original_list, "li")))

    assert [child.tag.rpartition("}")[2] for child in original_list] == ["li", "li"]
    notes = next(
        element
        for element in elements(first_item, "ol")
        if "lg-notes" in (element.get("class") or "").split()
    )
    text = "".join(notes.itertext())
    assert "pointed roughly north" in text
    assert "указывал примерно на север" in text
    assert "Roughly подчёркивает приблизительность." in text
    assert first_item in notes.iterancestors()


def test_footnote_reference_in_translation_stays_a_link(tmp_path: Path) -> None:
    """Footnote reference in translation remains a link rather than bare text numeral (QA-08)."""
    source = build_epub(
        tmp_path / "source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                '<p>Nobody liked her face.<a epub:type="noteref" href="#fn1" id="fnref1">1</a>'
                " It was a pity.</p>"
                '<aside epub:type="footnote" id="fn1"><p>A plain face. '
                '<a href="#fnref1">↩</a></p></aside>'
            )
        },
        toc=[("chapter1.xhtml", "Chapter One")],
    )
    dry = run_export(source, tmp_path=tmp_path / "dry", book_id="book-1")
    (paragraph,) = paragraphs_of(dry.imported.document, 0)
    results: Mapping[str, BlockProcessingResult] = {
        paragraph.id: BlockProcessingResult(
            block_id=paragraph.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Никому не нравилось её лицо.[^1] Жаль.",
        )
    }

    run = run_export(
        source, tmp_path=tmp_path / "full", book_id="book-1", block_results=results
    )

    chapter = documents_of(run.path)["OEBPS/chapter1.xhtml"]
    translation = next(
        element
        for element in elements(chapter, "p")
        if element.get("class") == "lg-tr"
    )
    original = next(
        link
        for element in elements(chapter, "p")
        if "lg-src" in (element.get("class") or "").split()
        and "her face" in "".join(element.itertext())
        for link in elements(element, "a")
        if link.get("{http://www.idpf.org/2007/ops}type") == "noteref"
    )
    (link,) = elements(translation, "a")
    assert "".join(translation.itertext()) == "Никому не нравилось её лицо.1 Жаль."
    assert translation.text == "Никому не нравилось её лицо."
    assert link.text == "1"
    assert link.get("href") == original.get("href")
    assert link.get("href").endswith("#fn1")
    assert link.get("{http://www.idpf.org/2007/ops}type") == "noteref"
    assert link.get("id") is None


@pytest.fixture
def book_with_notes_page(tmp_path: Path) -> Path:
    """Two chapters with a dedicated footnotes page standing between them."""
    return build_epub(
        tmp_path / "notes-source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                '<p>Nobody liked her face.<a epub:type="noteref" href="notes.xhtml#fn1"'
                ' id="fnref1">1</a> It was a pity.</p>'
            ),
            "notes.xhtml": xhtml_document(
                "<h1>Notes</h1>"
                '<aside epub:type="footnote" id="fn1"><p>A plain face. '
                '<a href="chapter1.xhtml#fnref1">↩</a></p></aside>',
                title="Notes",
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1><p>The town appeared at dusk.</p>"
            ),
        },
        toc=[
            ("chapter1.xhtml", "Chapter One"),
            ("notes.xhtml", "Notes"),
            ("chapter2.xhtml", "Chapter Two"),
        ],
    )


def test_notes_page_is_translated_but_not_dressed_as_a_chapter(
    book_with_notes_page: Path, tmp_path: Path
) -> None:
    """Notes page: translated, but without recap, Before You Read, or chapter markup (QA-04)."""
    dry = run_export(book_with_notes_page, tmp_path=tmp_path / "dry", book_id="book-1")
    document = dry.imported.document
    first, notes, second = document.ordered_sections
    footnote = next(
        block
        for block in notes.ordered_blocks
        if block.type is BlockType.FOOTNOTE and block.text
    )
    results: Mapping[str, BlockProcessingResult] = {
        footnote.id: BlockProcessingResult(
            block_id=footnote.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Некрасивое лицо.",
        )
    }
    materials = {
        section.id: LearningMaterial.for_chapter(
            section_id=section.id,
            before_you_read=(
                BeforeYouReadEntry(expression=f"idiom of {section.title}", explanation="оборот"),
            ),
            chapter_summary=f"Summary of {section.title}.",
            language_notes=(),
        )
        for section in (first, notes, second)
    }

    run = run_export(
        book_with_notes_page,
        tmp_path=tmp_path / "full",
        book_id="book-1",
        block_results=results,
        learning_materials=materials,
    )

    chapters = documents_of(run.path)
    notes_page = chapters["OEBPS/notes.xhtml"]
    notes_text = "".join(notes_page.itertext())
    assert not [
        element
        for element in elements(notes_page, "section")
        if element.get("{http://www.idpf.org/2007/ops}type") == "chapter"
    ]
    assert "Previously" not in notes_text
    assert "Before You Read" not in notes_text
    assert "Некрасивое лицо." in notes_text
    assert "A plain face." in notes_text
    following = "".join(chapters["OEBPS/chapter2.xhtml"].itertext())
    assert "Summary of Chapter One." in following
    assert "Summary of Notes." not in following
    assert "idiom of Chapter Two" not in following
    assert "Before You Read" not in following


def test_front_matter_and_first_story_chapter_rules(tmp_path: Path) -> None:
    """Title and contents do not receive help, and the first story chapter gets no previously section."""
    epub_path = build_epub(
        tmp_path / "book_with_front_matter.epub",
        documents={
            "title.xhtml": xhtml_document(
                "<h1>Alice’s Adventures in Wonderland</h1>"
                "<h2>by Lewis Carroll</h2>"
                "<h2>Contents</h2>"
                "<table><tr><td>Chapter One</td></tr><tr><td>Chapter Two</td></tr></table>"
            ),
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                "<p>Alice was beginning to get very tired.</p>"
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1>"
                "<p>Curiouser and curiouser cried Alice.</p>"
            ),
        },
        toc=[
            ("title.xhtml", "Contents"),
            ("chapter1.xhtml", "Chapter One"),
            ("chapter2.xhtml", "Chapter Two"),
        ],
        title="Alice’s Adventures in Wonderland",
    )

    dry = run_export(epub_path, tmp_path=tmp_path / "dry", book_id="book-front-matter")
    document = dry.imported.document

    title_sec, ch1_sec, ch2_sec = document.ordered_sections

    results = {}
    for block in title_sec.blocks:
        results[block.id] = BlockProcessingResult(
            block_id=block.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Перевод титула.",
            glossary_hints=(
                GlossaryHint(original="Alice", translation="Алиса"),
            ),
        )

    ch1_para = next(b for b in ch1_sec.blocks if b.type is BlockType.PARAGRAPH)
    for block in ch1_sec.blocks:
        if block.type is BlockType.PARAGRAPH:
            results[block.id] = BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Алиса начала очень уставать.",
                glossary_hints=(
                    GlossaryHint(original="tired", translation="уставать"),
                ),
                language_notes=(
                    LanguageNote(
                        id="note-1",
                        block_id=block.id,
                        original_excerpt="tired",
                        note="Разговорная заметка.",
                    ),
                ),
            )

    for block in ch2_sec.blocks:
        if block.type is BlockType.PARAGRAPH:
            results[block.id] = BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Все чудесатее и чудесатее вскричала Алиса.",
            )

    materials = {
        title_sec.id: LearningMaterial.for_chapter(
            section_id=title_sec.id,
            before_you_read=(),
            chapter_summary="This opening section contains only the title page.",
            language_notes=(),
        ),
        ch1_sec.id: LearningMaterial.for_chapter(
            section_id=ch1_sec.id,
            before_you_read=(
                BeforeYouReadEntry(
                    expression="out of the way",
                    explanation="Необычный, странный. Передавай как забавное искажение.",
                ),
            ),
            chapter_summary="Alice follows the White Rabbit down the rabbit-hole.",
            language_notes=results[ch1_para.id].language_notes,
        ),
        ch2_sec.id: LearningMaterial.for_chapter(
            section_id=ch2_sec.id,
            before_you_read=(),
            chapter_summary="Alice grows very large in the hall.",
            language_notes=(),
        ),
    }

    run = run_export(
        epub_path,
        tmp_path=tmp_path / "full",
        book_id="book-front-matter",
        block_results=results,
        learning_materials=materials,
    )

    chapters = documents_of(run.path)

    # Learner export (layout from the results) drops the title page entirely.
    _expect_front_matter_file(run.path, "title.xhtml", listed=False)
    plain_path = _write_without_layout(
        epub_path,
        tmp_path / "plain",
        "book-front-matter",
        results,
        materials,
    )
    _expect_front_matter_file(plain_path, "title.xhtml", listed=True)
    title_doc = documents_of(plain_path)["OEBPS/title.xhtml"]
    title_text = "".join(title_doc.itertext())
    title_classes = [(el.get("class") or "").split() for el in elements(title_doc, "*")]
    assert not any("lg-tr" in classes or "lg-notes" in classes for classes in title_classes)
    assert "Перевод титула." not in title_text
    assert "Алиса" not in title_text

    # 2. Verify first story chapter (Chapter 1)
    ch1_doc = chapters["OEBPS/chapter1.xhtml"]
    ch1_text = "".join(ch1_doc.itertext())
    ch1_classes = [el.get("class") for el in elements(ch1_doc, "section") if el.get("class")]
    assert "linguary-previously" not in ch1_classes
    assert "Previously" not in ch1_text
    assert "title page" not in ch1_text
    # This layout has no `before_you_read` section key, so the card stays out.
    assert "Before You Read" not in ch1_text
    assert "Необычный, странный." not in ch1_text
    plain_ch1 = "".join(documents_of(plain_path)["OEBPS/chapter1.xhtml"].itertext())
    assert "Необычный, странный." in plain_ch1
    assert "Передавай как" not in plain_ch1
    # Chapter 1 notes keep the ln-ch01 namespace (front matter does not shift it).
    note_ids = [
        el.get("id")
        for el in elements(ch1_doc, "li")
        if (el.get("id") or "").startswith("ln-")
    ]
    assert note_ids == ["ln-ch01-001", "ln-ch01-002"]
    language = next(
        el for el in elements(ch1_doc, "li") if "Разговорная заметка." in "".join(el.itertext())
    )
    assert language.get("id") == "ln-ch01-002"
    assert not elements(ch1_doc, "aside")

    # 3. Verify second story chapter (Chapter 2) — contains previously from Chapter 1
    ch2_doc = chapters["OEBPS/chapter2.xhtml"]
    ch2_text = "".join(ch2_doc.itertext())
    ch2_aside_classes = [el.get("class") for el in elements(ch2_doc, "aside") if el.get("class")]
    assert "linguary-previously" in ch2_aside_classes
    assert "Previously in Chapter One" in ch2_text
    assert "Alice follows the White Rabbit" in ch2_text


def test_learner_export_keeps_editorial_front_matter_and_drops_toc_and_promo(tmp_path: Path) -> None:
    """Learner export keeps cover/title/dedication/copyright source-only and drops duplicate TOC and promos."""
    epub_path = build_epub(
        tmp_path / "cover-and-front.epub",
        documents={
            "cover.xhtml": xhtml_document("<h1>Cover</h1><p>The cloak.</p>", title="Cover"),
            "title.xhtml": xhtml_document("<h1>The Great Novel</h1>", title="Title Page"),
            "dedication.xhtml": xhtml_document("<p>For my friends.</p>", title="Dedication"),
            "copyright.xhtml": xhtml_document(
                "<p>Copyright 2026 Author. All rights reserved.</p>", title="Copyright"
            ),
            "contents.xhtml": xhtml_document(
                "<h1>Contents</h1><p>Chapter One</p>", title="Contents"
            ),
            "also_by.xhtml": xhtml_document(
                "<h1>Also by the Author</h1><p>Other books.</p>", title="Also by the Author"
            ),
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1><p>The tale starts on this page.</p>",
                title="Chapter One",
            ),
        },
        toc=[
            ("cover.xhtml", "Cover"),
            ("title.xhtml", "Title Page"),
            ("dedication.xhtml", "Dedication"),
            ("copyright.xhtml", "Copyright"),
            ("contents.xhtml", "Contents"),
            ("also_by.xhtml", "Also by the Author"),
            ("chapter1.xhtml", "Chapter One"),
        ],
        title="The Great Novel",
    )
    dry = run_export(epub_path, tmp_path=tmp_path / "dry", book_id="book-cover")
    document = dry.imported.document

    def section_at(suffix: str):
        found = [
            section
            for section in document.ordered_sections
            if section.source_resource_path.replace("\\", "/").endswith(suffix)
        ]
        assert len(found) == 1, [
            section.source_resource_path for section in document.ordered_sections
        ]
        return found[0]

    cover = section_at("cover.xhtml")
    title = section_at("title.xhtml")
    dedication = section_at("dedication.xhtml")
    copyright_sec = section_at("copyright.xhtml")
    contents = section_at("contents.xhtml")
    also_by = section_at("also_by.xhtml")
    chapter = section_at("chapter1.xhtml")
    assert document.is_cover_section(cover) and document.is_front_matter(cover)
    assert document.is_front_matter(title) and not document.is_cover_section(title)
    assert document.is_front_matter(dedication) and not document.is_cover_section(dedication)
    assert document.is_front_matter(copyright_sec) and not document.is_cover_section(copyright_sec)
    assert document.is_front_matter(contents)
    assert document.is_front_matter(also_by)
    assert not document.is_front_matter(chapter)
    paragraph = next(
        block for block in chapter.ordered_blocks if block.type is BlockType.PARAGRAPH
    )
    ded_block = next(
        block for block in dedication.ordered_blocks if block.type is BlockType.PARAGRAPH
    )
    run = run_export(
        epub_path,
        tmp_path=tmp_path / "full",
        book_id="book-cover",
        block_results={
            ded_block.id: BlockProcessingResult(
                block_id=ded_block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Для моих друзей.",
            ),
            paragraph.id: BlockProcessingResult(
                block_id=paragraph.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Сказка начинается на этой странице.",
            ),
        },
    )

    _expect_front_matter_file(run.path, "cover.xhtml", listed=True)
    _expect_front_matter_file(run.path, "title.xhtml", listed=True)
    _expect_front_matter_file(run.path, "dedication.xhtml", listed=True)
    _expect_front_matter_file(run.path, "copyright.xhtml", listed=True)
    _expect_front_matter_file(run.path, "contents.xhtml", listed=False)
    _expect_front_matter_file(run.path, "also_by.xhtml", listed=False)
    _expect_front_matter_file(run.path, "chapter1.xhtml", listed=True)

    # Editorial front matter stays source-only even when block_results contains a translation.
    ded_doc = documents_of(run.path)["OEBPS/dedication.xhtml"]
    assert "For my friends." in "".join(ded_doc.itertext())
    assert "Для моих друзей." not in "".join(ded_doc.itertext())
    assert not any(
        "lg-tr" in (el.get("class") or "").split() for el in elements(ded_doc, "p")
    )


def test_wp7_end_to_end_cover_pagebreak_and_clean_dc_metadata(tmp_path: Path) -> None:
    """WP7 e2e: cover-image property, clean .lg-cover, leading pagebreak id transfer, and verify_exported_epub."""
    from linguary.adapters.epub.writer import verify_exported_epub

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    source = build_epub(
        tmp_path / "wp7-source.epub",
        documents={
            "cover.xhtml": xhtml_document(
                '<img src="cover.png" alt="Book Cover"/>', title="Cover"
            ),
            "chapter1.xhtml": xhtml_document(
                '<p class="pagebreak" id="ch1-anchor">&#160;</p>'
                "<h1>Chapter One</h1>"
                "<p>Harry waited quietly.</p>",
                title="Chapter One",
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1>"
                '<p>Return to <a href="chapter1.xhtml#ch1-anchor">chapter one</a>.</p>',
                title="Chapter Two",
            ),
        },
        toc=[
            ("cover.xhtml", "Cover"),
            ("chapter1.xhtml", "Chapter One"),
            ("chapter2.xhtml", "Chapter Two"),
        ],
        extra_files={"cover.png": png_bytes},
        title="WP7 Book",
    )

    run = run_export(source, tmp_path=tmp_path / "out", book_id="book-wp7")
    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()

    pkg = package_of(run.path)
    cover_items = [
        item
        for item in pkg.iter("{http://www.idpf.org/2007/opf}item")
        if item.get("href") == "cover.png"
    ]
    assert len(cover_items) == 1
    assert cover_items[0].get("properties") == "cover-image"

    docs = documents_of(run.path)
    cover_doc = docs["OEBPS/cover.xhtml"]
    assert any("lg-cover" in (el.get("class") or "").split() for el in elements(cover_doc, "div"))
    assert not any("lg-unit" in (el.get("class") or "").split() for el in elements(cover_doc, "div"))

    ch1_doc = docs["OEBPS/chapter1.xhtml"]
    ch1_sections = [
        el
        for el in elements(ch1_doc, "section")
        if el.get("{http://www.idpf.org/2007/ops}type") == "chapter"
    ]
    assert len(ch1_sections) == 1
    assert ch1_sections[0].get("id") == "ch1-anchor"
    assert not any(
        "pagebreak" in (el.get("class") or "").split() for el in elements(ch1_doc, "p")
    )

    ch2_doc = docs["OEBPS/chapter2.xhtml"]
    assert any(a.get("href") == "chapter1.xhtml#ch1-anchor" for a in elements(ch2_doc, "a"))


def test_fragment_assistance_follows_the_complete_split_original(tmp_path: Path) -> None:
    source = build_epub(
        tmp_path / "split-source.epub",
        documents={"chapter.xhtml": xhtml_document(
            '<h1>Chapter One</h1><p id="original"><b>Repeated phrase.</b> '
            + 'The traveller walked along the winding road. ' * 300
            + '<a href="https://example.com">linked ending</a>.</p>'
        )},
        toc=[("chapter.xhtml", "Chapter One")],
    )
    dry = run_export(source, tmp_path=tmp_path / "dry")
    parts = paragraphs_of(dry.imported.document, 0)
    assert len(parts) == 1
    part = parts[0]
    assert "split_group" not in part.attributes
    assert len(part.segment_spans) > 1
    assert "".join(part.text[span.start:span.end] for span in part.segment_spans) == part.text
    anchors = (SourceAnchor(part.id, 0, 10, part.text[:10]),)
    help_item = FragmentAssistance(
        "one-difficulty", ("one-point",), "sentence_rephrase",
        "The traveller continued along the road.", anchors,
    )
    result = BlockProcessingResult(
        part.id, BlockTreatment.READ_AS_IS, fragment_assistances=(help_item,),
    )
    run = run_export(source, tmp_path=tmp_path / "full", block_results={part.id: result})
    root = documents_of(run.path)["OEBPS/chapter.xhtml"]
    serialized = etree.tostring(root, encoding=str)
    assert "linguary-paragraph-fragment" not in serialized
    assert "linguary-fragment-help" not in serialized
    assert "linguary-help-reference" not in serialized
    sources = [
        paragraph
        for paragraph in elements(root, "p")
        if "lg-src" in (paragraph.get("class") or "").split()
    ]
    assert "".join(_plain(paragraph) for paragraph in sources) == part.text
    assert [node.text for node in elements(root, "h1")] == ["Chapter One"]
    assert "".join(_plain(node) for node in elements(root, "b")) == "Repeated phrase."
    source_links = [
        link for link in elements(root, "a") if link.get("href") == "https://example.com"
    ]
    assert "".join(link.text or "" for link in source_links) == "linked ending"
    help_items = [
        item
        for item in elements(root, "li")
        if "The traveller continued along the road." in "".join(item.itertext())
    ]
    assert len(help_items) == 1
    markers = [
        link
        for link in elements(root, "a")
        if "lg-ref" in (link.get("class") or "").split()
    ]
    assert len(markers) == 1
    assert markers[0].get("href") == f"#{help_items[0].get('id')}"
    assert "Помощь пока не подготовлена." not in serialized
    # Long untranslated unit receives .lg-unit-long without screen-only ↩ backref links.
    backrefs = [
        link
        for link in elements(root, "a")
        if "lg-backref" in (link.get("class") or "").split()
    ]
    assert backrefs == []
    assert "↩" not in serialized


def pronunciation_book(tmp_path):
    """Two sections, repeated invented form, second reading and unconfirmed name."""
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence
    source = build_epub(tmp_path / 'pronunciation.epub', documents={
        'chapter1.xhtml': xhtml_document('<h1>Chapter One</h1><p>A <em>zorph</em>.</p>'
            '<p id="linguary-pronunciation">An existing anchor.</p>'),
        'chapter2.xhtml': xhtml_document('<h1>Chapter Two</h1><p>zorph again.</p>'
            '<p>Yesterday zorph.</p><p>Unconfirmed Xyzzy.</p>'),
    }, toc=[('chapter1.xhtml', 'Chapter One'), ('chapter2.xhtml', 'Chapter Two')])
    document = run_export(source, tmp_path=tmp_path / 'dry').imported.document
    results = {}
    for section in document.ordered_sections:
        for block in section.ordered_blocks:
            if 'zorph' not in block.text:
                continue
            ipa = 'zɛp' if block.text.startswith('Yesterday') else 'zɔːp'
            start = block.text.index('zorph')
            item = PronunciationAssistance(SourceAnchor(block.id, start, start + 5, 'zorph'),
                'zorph', ipa, 'uk', 'ph-past' if ipa == 'zɛp' else 'ph-present',
                PronunciationEvidence('synthetic-private', 'test-1', 'entry-' + ipa, 'private-sense',
                    'verb', 'zorph', ipa, 'Invented test data'))
            results[block.id] = BlockProcessingResult(block_id=block.id, treatment=BlockTreatment.READ_AS_IS,
                                                     pronunciation_assistances=(item,))
    return source, document, results


def pronunciation_export(tmp_path):
    source, document, results = pronunciation_book(tmp_path)
    run = run_export(source, tmp_path=tmp_path / 'result', block_results=dict(reversed(list(results.items()))))
    return run, document, results


def pronunciation_nodes(path, tag, css_class):
    return [
        (name, node)
        for name, root in documents_of(path).items()
        if not name.endswith("linguary/legend.xhtml")
        for node in elements(root, tag)
        if css_class in node.get("class", "").split()
    ]


def test_pronunciation_epub_primary_and_repeat_links(tmp_path):
    """Standalone IPA deduplicates book-wide by lemma and renders as a clean IPA line without prefix or inline markers."""
    run, _, _ = pronunciation_export(tmp_path)
    notes = pronunciation_nodes(run.path, 'span', 'lg-ipa')
    references = pronunciation_nodes(run.path, 'a', 'lg-ref')
    assert len(notes) == 1 and references == []
    assert [node.text for _, node in notes] == ['/zɔːp/']
    kinds = pronunciation_nodes(run.path, 'span', 'lg-kind')
    assert kinds == []


def test_pronunciation_epub_matches_web_projection(tmp_path):
    from linguary.application.pronunciation_projection import project_pronunciations
    run, document, results = pronunciation_export(tmp_path)
    projected = project_pronunciations(tuple(b for s in document.ordered_sections for b in s.ordered_blocks), results)
    notes = pronunciation_nodes(run.path, 'span', 'lg-ipa')
    references = pronunciation_nodes(run.path, 'a', 'lg-ref')
    # Book-wide standalone IPA lemma deduplication keeps the first primary occurrence of `zorp`, without inline markers.
    assert len(notes) == 1 and references == []
    primary = next(item for item in projected if item.is_primary)
    assert [node.text for _, node in notes] == [primary.ipa]
    # Single-variant UK book hides redundant `(UK)` tag on every note.
    assert primary.variant.upper() not in (notes[0][1].tail or '')
    assert all('private' not in ''.join(root.itertext()) for root in documents_of(run.path).values())


def test_pronunciation_epub_backlinks(tmp_path):
    run, _, _ = pronunciation_export(tmp_path)
    references = pronunciation_nodes(run.path, 'a', 'lg-ref')
    assert references == []
    epub_type = '{http://www.idpf.org/2007/ops}type'
    links = [link for root in documents_of(run.path).values() for link in elements(root, 'a')]
    assert not any(link.get(epub_type) == 'backlink' for link in links)
    assert all('↩' not in (link.text or '') for link in links)


def test_pronunciation_epub_original_markup_unchanged(tmp_path):
    run, _, _ = pronunciation_export(tmp_path)
    first = next(root for name, root in documents_of(run.path).items() if name.endswith('chapter1.xhtml'))
    original = next(p for p in elements(first, 'p') if _plain(p) == 'A zorph.')
    assert 'lg-src' in (original.get('class') or '').split()
    assert len(list(elements(original, 'em'))) == 1
    assert _plain(elements(original, 'em')[0]) == 'zorph'
    for marker in list(elements(original, 'a')):
        previous = marker.getprevious()
        if marker.tail:
            if previous is None:
                marker.getparent().text = (marker.getparent().text or '') + marker.tail
            else:
                previous.tail = (previous.tail or '') + marker.tail
        marker.getparent().remove(marker)
    assert _plain(original) == 'A zorph.'
    assert [etree.QName(node).localname for node in original.iter()] == ['p', 'em']


def test_pronunciation_epub_guide_and_offline_reading(tmp_path, monkeypatch):
    import socket
    def no_network(*args, **kwargs):
        raise AssertionError('EPUB generation must not use the network')
    monkeypatch.setattr(socket, 'create_connection', no_network)
    run, _, _ = pronunciation_export(tmp_path)
    notes = pronunciation_nodes(run.path, 'span', 'lg-ipa')
    assert len(notes) == 1
    text = ''.join(''.join(root.itertext()) for root in documents_of(run.path).values())
    assert 'IPA — международная фонетическая транскрипция' not in text
    assert 'основное' not in text and 'вторичное' not in text and 'долгот' in text
    assert all('UK' not in (node.tail or '') for _, node in notes)
    assert all(not a.get('href', '').startswith(('http:', 'https:'))
               for root in documents_of(run.path).values() for a in elements(root, 'a'))


async def ipa_dict_export(tmp_path, *, chapter_path='chapter.xhtml'):
    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
    from linguary.domain.pronunciation import PronunciationAssistance

    source_path = build_epub(tmp_path / 'ipa-source.epub', documents={
        chapter_path: xhtml_document('<h1>Chapter One</h1><p>The colonel joined the queue.</p><p>The queue moved.</p>'),
    }, toc=[(chapter_path, 'Chapter One')])
    document = run_export(source_path, tmp_path=tmp_path / 'dry').imported.document
    source = IpaDictPronunciationSource()
    results = {}
    for block in document.blocks():
        items = []
        for form, variant in [('colonel', 'uk'), ('queue', 'us')]:
            if form not in block.text:
                continue
            entry, = (await source.lookup(form, variant)).entries
            start = block.text.index(form)
            items.append(PronunciationAssistance(SourceAnchor(block.id, start, start + len(form), form),
                form, entry.ipa, variant, 'ipa-' + form, entry.evidence))
        if items:
            results[block.id] = BlockProcessingResult(block.id, BlockTreatment.READ_AS_IS,
                                                     pronunciation_assistances=tuple(items))
    return run_export(source_path, tmp_path=tmp_path / 'result', block_results=results), document, results


async def test_ipa_dict_epub_omits_pronunciation_sources_page_and_provenance(tmp_path, monkeypatch):
    import socket
    from export_pipeline import package_of

    monkeypatch.setattr(socket, 'create_connection', lambda *args, **kwargs: pytest.fail('Network is forbidden'))
    run, _, _ = await ipa_dict_export(tmp_path)
    assert not pronunciation_nodes(run.path, 'section', 'linguary-pronunciation-sources')
    with zipfile.ZipFile(run.path) as archive:
        assert not any('pronunciation-sources' in name for name in archive.namelist())
    opf = package_of(run.path)
    record_links = [
        el
        for el in opf.iter()
        if el.tag.rpartition('}')[2] == 'link' and el.get('rel') == 'record'
    ]
    assert record_links == []


async def test_ws3_epub_export_ipa_key_friendly_wording_and_proper_name_case(tmp_path):
    """WS-3 smoke: exported ipa-key.xhtml uses friendly Russian copy and preserves Yvonne/Hermione/Seamus case."""
    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
    from linguary.domain.pronunciation import PronunciationAssistance

    filler = ' '.join(['calm'] * 750)
    source_path = build_epub(
        tmp_path / 'ws3-names.epub',
        documents={
            'chapter.xhtml': xhtml_document(
                f'<h1>Chapter One</h1><p>Yvonne, Hermione, and Seamus loved onomatopoeia {filler}.</p>'
            ),
        },
        toc=[('chapter.xhtml', 'Chapter One')],
    )
    document = run_export(source_path, tmp_path=tmp_path / 'dry').imported.document
    source = IpaDictPronunciationSource()
    results = {}
    for block in document.blocks():
        items = []
        for form in ('Yvonne', 'Hermione', 'Seamus', 'onomatopoeia'):
            if form not in block.text:
                continue
            entry, = (await source.lookup(form, 'uk')).entries
            start = block.text.index(form)
            items.append(
                PronunciationAssistance(
                    SourceAnchor(block.id, start, start + len(form), form),
                    form,
                    entry.ipa,
                    'uk',
                    f'ipa-{form}',
                    entry.evidence,
                )
            )
        if items:
            results[block.id] = BlockProcessingResult(
                block.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=tuple(items)
            )
    run = run_export(source_path, tmp_path=tmp_path / 'result', block_results=results)
    docs = documents_of(run.path)
    ipa_key_doc = next(root for name, root in docs.items() if name.endswith('ipa-key.xhtml'))
    ipa_key_text = ''.join(ipa_key_doc.itertext())
    assert 'слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)' in ipa_key_text
    assert 'второе, более слабое ударение в длинном слове' in ipa_key_text
    assert 'неясн' not in ipa_key_text.casefold()
    assert 'побочн' not in ipa_key_text.casefold()

    terms = [node.text for _, node in pronunciation_nodes(run.path, 'span', 'lg-term')]
    assert terms[:3] == ['Yvonne', 'Hermione', 'Seamus']


async def test_ipa_dict_epub_original_and_backlinks_unchanged(tmp_path):
    run, _, _ = await ipa_dict_export(tmp_path)
    originals = [node for root in documents_of(run.path).values() for node in elements(root, 'p')
                 if 'lg-src' in (node.get('class') or '').split()
                 and _plain(node) in ('The colonel joined the queue.', 'The queue moved.')]
    assert len(originals) == 2
    notes = pronunciation_nodes(run.path, 'span', 'lg-ipa')
    references = pronunciation_nodes(run.path, 'a', 'lg-ref')
    # Standalone IPA lemma deduplication keeps `colonel` and the first `queue` (2 instead of 3), without inline markers.
    assert len(notes) == 2 and references == []
    assert sorted(node.text for _, node in notes) == ['/kju/', '/ˈkɜːnəl/']
    backlinks = [link for root in documents_of(run.path).values() for link in elements(root, 'a')
                 if link.get('{http://www.idpf.org/2007/ops}type') == 'backlink']
    assert backlinks == []
    assert pronunciation_nodes(run.path, 'a', 'linguary-pronunciation-sources-link') == []
    assert '↩' not in ''.join(''.join(root.itertext()) for root in documents_of(run.path).values())


def test_legacy_semantic_epub_needs_no_new_license_fields(tmp_path):
    run, _, _ = pronunciation_export(tmp_path)
    assert not pronunciation_nodes(run.path, 'section', 'linguary-pronunciation-sources')
    with zipfile.ZipFile(run.path) as archive:
        assert not any(name.endswith('pronunciation-sources.json') for name in archive.namelist())


def test_mr_q4_standalone_ipa_gloss_epub_html_and_epubcheck(tmp_path):
    """MR Q4 E2E: standalone IPA gloss renders in EPUB, legend, HTML reader, and passes real epubcheck."""
    from dataclasses import replace
    from linguary.adapters.epub.html_exporter import export_epub_to_html
    from linguary.adapters.epub.writer import EpubExportWriter, EpubWriteRequest, verify_exported_epub
    from linguary.adapters.validation.epubcheck import EpubCheckValidator
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.application.ports.export_validation import ExportValidationRequest
    from linguary.domain import (
        BlockProcessingResult,
        BlockTreatment,
        ConceptType,
        TermConcept,
        TermStatus,
        TermVariant,
    )
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    text = 'She gave a mysterious smile to Hermione near the colonel.'
    filler = ' '.join(['quiet'] * 600)
    source_path = build_epub(
        tmp_path / 'mr-q4.epub',
        documents={
            'ch1.xhtml': xhtml_document(
                f'<h1>Chapter 1</h1><p>{text}</p><p>{filler}</p>',
                title='Chapter 1',
            )
        },
        toc=[('ch1.xhtml', 'Chapter 1')],
    )
    document = EbookLibEpubReader().read(
        EpubReadRequest(book_id='book-mr-q4', source_path=str(source_path), target_language='ru')
    ).document
    document = replace(
        document,
        metadata=replace(document.metadata, identifier='urn:uuid:11111111-2222-3333-4444-555555555555'),
    )
    para = next(b for b in document.blocks() if 'mysterious' in b.text)

    def _ev(word: str, ipa: str, *, proper: bool = False) -> PronunciationEvidence:
        return PronunciationEvidence(
            'wiktionary-kaikki',
            'wiktionary-kaikki@2026-10-30:parser-1',
            f'uk:1:{word}',
            None,
            'proper_noun' if proper else None,
            word,
            ipa,
            'Wiktionary / Kaikki',
            kind='lexicon_form',
            license_id='CC-BY-SA-4.0',
            source_uri='https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz',
        )

    def _pa(word: str, ipa: str, pid: str, *, proper: bool = False, gloss: str | None = None) -> PronunciationAssistance:
        start = para.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(para.id, start, start + len(word), word),
            word,
            ipa,
            'uk',
            pid,
            _ev(word, ipa, proper=proper),
            gloss=gloss,
        )

    results = {
        para.id: BlockProcessingResult(
            block_id=para.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text='Она загадочно улыбнулась Гермионе рядом с полковником.',
            pronunciation_assistances=(
                _pa('mysterious', 'mɪˈstɪərɪəs', 'ph-myst', gloss='таинственный'),
                _pa('Hermione', 'həˈmaɪəni', 'ph-herm', proper=True, gloss=None),
                _pa('colonel', 'ˈkɜːnəl', 'ph-col', gloss=None),
            ),
        )
    }
    concepts = (
        TermConcept(
            id='c-hermione',
            book_id='book-mr-q4',
            type=ConceptType.PERSON,
            canonical_source_text='Hermione Granger',
            status=TermStatus.APPROVED,
            variants=(TermVariant('c-hermione', 'ru', 'Гермиона Грейнджер', TermStatus.APPROVED),),
        ),
    )
    layout = build_book_layout(
        LayoutInputs(document=document, results=results, analyses=(), concepts=concepts, reader_level='a2')
    )
    out_epub = tmp_path / 'out-mr-q4.epub'
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(out_epub),
            source_epub_path=str(source_path),
            block_results=results,
            layout=layout,
        )
    )
    assert verify_exported_epub(out_epub) == ()

    docs = documents_of(out_epub)
    ch_root = next(root for name, root in docs.items() if name.endswith('ch1.xhtml'))
    ipa_group = next(li for li in elements(ch_root, 'li') if 'lg-ipa-group' in (li.get('class') or '').split())
    assert ''.join(ipa_group.itertext()) == (
        'mysterious /mɪˈstɪəriəs/ — таинственный; Hermione /həˈmaɪəni/ — Гермиона; colonel /ˈkɜːnəl/'
    )
    gloss_texts = [
        ''.join(el.itertext())
        for el in elements(ipa_group, 'span')
        if 'lg-ipa-gloss' in (el.get('class') or '').split()
    ]
    assert gloss_texts == ['таинственный', 'Гермиона']

    legend_root = next(root for name, root in docs.items() if name.endswith('legend.xhtml'))
    legend_text = ''.join(legend_root.itertext())
    assert 'Слова с произношением и кратким переводом (без цифры в тексте) идут отдельной строкой под абзацем.' in legend_text
    assert 'mysterious /mɪˈstɪəriəs/ — таинственный' in legend_text

    # Single-file HTML reader preserves `<span class="lg-ipa-gloss">` and legend example.
    html_dir = tmp_path / 'html'
    export_epub_to_html(out_epub, html_dir)
    html_content = (html_dir / 'index.html').read_text(encoding='utf-8')
    assert '<span class="lg-ipa-gloss">таинственный</span>' in html_content
    assert '<span class="lg-ipa-gloss">Гермиона</span>' in html_content

    # Run real epubcheck when installed in the environment.
    validator = EpubCheckValidator()
    if validator.availability().available:
        report = validator.validate(ExportValidationRequest(epub_path=str(out_epub)))
        assert report.available is True
        assert report.issues == (), report.issues
