"""EPUB export: `import -> export` cycle without LLM on the book test suite (P2.T5)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from conftest import FIXTURE_DIRECTORY
from epub_builder import build_epub, xhtml_document
from export_pipeline import documents_of, elements, package_of, run_export, spine_hrefs

from linguary.adapters.epub import EbookLibEpubReader, verify_exported_epub
from linguary.application.ports.epub import EpubReadRequest, ExportWarningKind
from linguary.domain import (
    BlockType, BlockTreatment, BlockProcessingResult, SupportStatus,
)
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.learning import FragmentAssistance

#: Suite of test EPUBs (PRD § 28.1): every book must survive export.
FIXTURES = (
    "synthetic_story",
    "beowulf",
    "great_gatsby",
    "dracula",
    "alice_rackham",
)


def anchors_of(root) -> set[str]:
    """Identifiers declared within the document."""
    return {
        identifier
        for element in root.iter()
        if (identifier := element.get("id")) is not None
    }


@pytest.mark.parametrize("name", FIXTURES)
def test_structure_only_export_passes_built_in_checks(
    name: str, tmp_path: Path
) -> None:
    """Each book in the fixture suite rebuilds and passes all built-in checks."""
    run = run_export(FIXTURE_DIRECTORY / f"{name}.epub", tmp_path=tmp_path)

    assert run.path.is_file()
    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()


@pytest.mark.parametrize("name", FIXTURES)
def test_exported_book_imports_back_with_the_same_chapters(
    name: str, tmp_path: Path
) -> None:
    """Rebuilt book imports back successfully, preserving chapters in the same order."""
    run = run_export(FIXTURE_DIRECTORY / f"{name}.epub", tmp_path=tmp_path)

    again = EbookLibEpubReader().read(
        EpubReadRequest(
            book_id="reimported", source_path=str(run.path), target_language="ru"
        )
    )

    assert [section.title for section in again.document.ordered_sections] == [
        section.title for section in run.imported.document.ordered_sections
    ]
    assert any(block.text for block in again.document.blocks())


@pytest.mark.parametrize("name", FIXTURES)
def test_chapter_order_matches_the_source_book(name: str, tmp_path: Path) -> None:
    """Chapter order in the exported book matches the reading order of the source book."""
    run = run_export(FIXTURE_DIRECTORY / f"{name}.epub", tmp_path=tmp_path)

    assert spine_hrefs(run.path) == tuple(
        section.source_resource_path
        for section in run.imported.document.ordered_sections
    )


def test_images_survive_export_including_those_inside_tables(tmp_path: Path) -> None:
    """All images survive export, including those nested inside tables.

    The importer parses a table as a single `PRESERVE_OPAQUE` block without descending
    into it, so some illustrations lack a dedicated `Image` block. The exporter transfers
    such blocks with their original markup, ensuring no illustrations are lost.
    """
    run = run_export(FIXTURE_DIRECTORY / "alice_rackham.epub", tmp_path=tmp_path)

    image_blocks = [
        block for block in run.imported.document.blocks() if block.type is BlockType.IMAGE
    ]
    exported = [
        element
        for root in documents_of(run.path).values()
        for element in elements(root, "img")
    ]
    with zipfile.ZipFile(run.path) as archive:
        names = set(archive.namelist())

    assert len(image_blocks) == 29
    assert len(exported) == 42
    assert any(
        element.get("src") == "2058487975940264262_cover.jpg" for element in exported
    )
    assert all(
        f"OEBPS/{element.get('src')}" in names for element in exported
    )
    assert all(
        (element.get("width") or "").isdigit()
        and int(element.get("width") or "0") > 0
        and (element.get("height") or "").isdigit()
        and int(element.get("height") or "0") > 0
        for element in exported
    )
    with zipfile.ZipFile(run.path) as archive:
        infos = archive.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert infos[0].external_attr == (0o644 << 16)
        for info in infos[1:]:
            assert info.external_attr == (0o644 << 16)
            if info.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif")):
                assert info.compress_type == zipfile.ZIP_STORED
            else:
                assert info.compress_type == zipfile.ZIP_DEFLATED


def test_internal_links_and_footnotes_resolve_after_export(tmp_path: Path) -> None:
    """Internal links and footnote references in the exported book resolve properly."""
    run = run_export(FIXTURE_DIRECTORY / "beowulf.epub", tmp_path=tmp_path)
    documents = documents_of(run.path)
    anchors = {name: anchors_of(root) for name, root in documents.items()}

    links = [
        (name, href)
        for name, root in documents.items()
        for element in elements(root, "a")
        if (href := element.get("href", "")).startswith("#")
        or (href and "#" in href and not href.startswith("http"))
    ]
    unresolved = [
        (name, href)
        for name, href in links
        for target in (_resolve(name, href),)
        if target[1] not in anchors.get(target[0], set())
    ]

    assert len(links) > 100
    assert unresolved == []


def test_metadata_of_the_book_is_preserved(tmp_path: Path) -> None:
    """Title, author, and languages of the book are carried over into the final file."""
    run = run_export(FIXTURE_DIRECTORY / "great_gatsby.epub", tmp_path=tmp_path)
    pkg = package_of(run.path)
    metadata = {
        element.tag.rpartition("}")[2]: element.text
        for element in pkg.iter()
        if element.tag.rpartition("}")[2] in ("title", "creator", "identifier")
    }
    languages = [
        element.text
        for element in pkg.iter()
        if element.tag.rpartition("}")[2] == "language"
    ]
    source = run.imported.document.metadata

    assert metadata["title"] == source.title
    assert metadata["creator"] == source.authors[0]
    assert languages == [
        run.imported.document.source_language,
        run.imported.document.target_language,
    ]
    assert metadata["identifier"] == source.identifier


def test_export_without_the_source_file_keeps_the_book_valid(tmp_path: Path) -> None:
    """A missing source EPUB does not break export: the book is built with a warning.

    Warnings are grouped by kind and chapter: Gutenberg illustrated books contain dozens
    of `PRESERVE_OPAQUE` structures, and emitting a warning per instance would flood logs.
    """
    run = run_export(
        FIXTURE_DIRECTORY / "alice_rackham.epub", tmp_path=tmp_path, keep_source=False
    )
    warnings = run.exported.warnings

    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()
    assert {warning.kind for warning in warnings} == {
        ExportWarningKind.OPAQUE_FRAGMENT_LOST
    }
    assert len(warnings) <= len(run.imported.document.sections)
    assert any("Всего таких случаев" in warning.message for warning in warnings)


def test_source_without_package_file_does_not_stop_export(tmp_path: Path) -> None:
    """A source EPUB that lost its package file after import does not abort export.

    `PRESERVE_OPAQUE` markup cannot be extracted from such an archive, so the book is built
    just like when the source file is missing: blocks are exported as text with a warning.
    """
    source = build_epub(
        tmp_path / "book.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<p>Text.</p><table><tr><td>Cell</td></tr></table>"
            )
        },
    )
    replaced = build_epub(
        tmp_path / "replaced.epub",
        documents={"chapter1.xhtml": xhtml_document("<p>Text.</p>")},
        include_container=False,
        archive_files={
            "META-INF/container.xml": (
                b'<?xml version="1.0" encoding="UTF-8"?>\n'
                b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                b'version="1.0"><rootfiles/></container>\n'
            )
        },
    )

    run = run_export(source, tmp_path=tmp_path, export_source=replaced)

    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()
    assert {warning.kind for warning in run.exported.warnings} == {
        ExportWarningKind.OPAQUE_FRAGMENT_LOST
    }


def test_htm_chapter_is_declared_as_xhtml(tmp_path: Path) -> None:
    """Chapter with `.htm` extension is declared in manifest as an XHTML document."""
    source = build_epub(
        tmp_path / "htm_chapter.epub",
        documents={"chapter01.htm": xhtml_document("<p>Text.</p>")},
    )

    run = run_export(source, tmp_path=tmp_path)

    media_types = {
        item.get("href"): item.get("media-type")
        for item in package_of(run.path).iter("{http://www.idpf.org/2007/opf}item")
    }
    assert media_types["chapter01.htm"] == "application/xhtml+xml"
    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()


def _resolve(name: str, href: str) -> tuple[str, str]:
    """Link represented as an (archive_document, anchor) pair."""
    path, _, fragment = href.partition("#")
    if not path:
        return name, fragment
    return f"OEBPS/{path}", fragment


def test_fragment_footnotes_resolve_without_colliding_with_source_ids(tmp_path: Path) -> None:
    source = build_epub(
        tmp_path / "references.epub",
        documents={"chapter.xhtml": xhtml_document(
            '<h1>Chapter One</h1><p id="linguary-help">An unusual expression.</p>'
            '<p><a href="#linguary-help">Return to the original.</a></p>'
        )},
        toc=[("chapter.xhtml", "Chapter One")],
    )
    dry = run_export(source, tmp_path=tmp_path / "dry")
    block = next(b for b in dry.imported.document.blocks() if b.text == "An unusual expression.")
    anchor = SourceAnchor(block.id, 3, 10, "unusual")
    assistance = FragmentAssistance("difficulty", ("point",), "unresolved", None, (anchor,))
    result = BlockProcessingResult(block.id, BlockTreatment.READ_AS_IS, fragment_assistances=(assistance,))
    run = run_export(source, tmp_path=tmp_path / "full", block_results={block.id: result})
    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()
    root = documents_of(run.path)["OEBPS/chapter.xhtml"]
    ids = [node.get("id") for node in root.iter() if node.get("id")]
    assert len(ids) == len(set(ids))
    assert ids.count("linguary-help") == 1
    epub_type = "{http://www.idpf.org/2007/ops}type"
    text = "".join(root.itertext())
    assert "Помощь пока не подготовлена." not in text
    assert "↩" not in text
    learning = [
        node
        for node in root.iter()
        if set((node.get("class") or "").split()) & {"lg-unit", "lg-notes", "lg-tr", "lg-ref", "lg-src"}
    ]
    assert learning
    assert all(node.get(epub_type) != "footnote" for node in learning)
    assert any(a.get("href") == "#linguary-help" for a in elements(root, "a"))


def test_pronunciation_epub_generated_ids_preserve_author_anchors(tmp_path):
    from test_epub_export_content import pronunciation_export
    run, _, _ = pronunciation_export(tmp_path)
    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()
    first = next(root for name, root in documents_of(run.path).items() if name.endswith('chapter1.xhtml'))
    original = next(node for node in first.iter() if node.get('id') == 'linguary-pronunciation')
    source = next(
        node for node in original.iter()
        if "lg-src" in (node.get("class") or "").split()
    )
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

    walk(source)
    assert "".join(chunks) == "An existing anchor."
    assert len([node for node in first.iter() if node.get("id") == "linguary-pronunciation"]) == 1


async def test_ipa_dict_epub_does_not_generate_pronunciation_sources_page(tmp_path):
    from test_epub_export_content import ipa_dict_export, pronunciation_nodes

    run, _, _ = await ipa_dict_export(tmp_path, chapter_path='linguary/pronunciation-sources.xhtml')
    assert pronunciation_nodes(run.path, 'section', 'linguary-pronunciation-sources') == []
    assert pronunciation_nodes(run.path, 'a', 'linguary-pronunciation-sources-link') == []
    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()


def test_scene_divider_elements_preserved_opaque_without_lost_warning(tmp_path: Path) -> None:
    """`<p>*</p>` and `<div>* * *</div>` export verbatim as opaque markup without OPAQUE_FRAGMENT_LOST."""
    source = build_epub(
        tmp_path / "dividers.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                "<p>Opening.</p>"
                "<p>*</p>"
                "<div class='sep'>* * *</div>"
                "<p>Closing.</p>"
            )
        },
        toc=[("chapter1.xhtml", "Chapter One")],
    )
    run = run_export(source, tmp_path=tmp_path)

    assert verify_exported_epub(run.path, expected_spine=spine_hrefs(run.path)) == ()
    assert not any(
        w.kind is ExportWarningKind.OPAQUE_FRAGMENT_LOST for w in run.exported.warnings
    )
    imported_blocks = list(run.imported.document.blocks())
    opaque_dividers = [b for b in imported_blocks if b.support_status is SupportStatus.PRESERVE_OPAQUE]
    assert [(b.type, b.text) for b in opaque_dividers] == [
        (BlockType.OTHER, "*"),
        (BlockType.OTHER, "* * *"),
    ]
    chapter_root = documents_of(run.path)["OEBPS/chapter1.xhtml"]
    assert [el.text for el in elements(chapter_root, "p") if el.text == "*"] == ["*"]
    assert [
        (el.get("class"), el.text)
        for el in elements(chapter_root, "div")
        if el.get("class") == "sep"
    ] == [("sep", "* * *")]
