"""Learner pages in the exported EPUB: legend, IPA key, who-is-who, chapter front.

The writer renders `BookLayout` and the existing learning materials. It does not
rebuild the lists. An empty tuple is no page and no contents entry.
"""

from __future__ import annotations

from pathlib import Path

from epub_builder import build_epub, xhtml_document
from export_pipeline import documents_of, elements, spine_hrefs

from linguary.adapters.epub import EbookLibEpubReader, EpubExportWriter
from linguary.adapters.epub import verify_exported_epub as public_verify
from linguary.adapters.epub.writer import verify_exported_epub
from linguary.adapters.pronunciation.source import SNAPSHOT, SOURCE_VERSION
from linguary.application.layout.book import BookLayout, ChapterLayout
from linguary.application.layout.ipa_reference import IpaSymbol
from linguary.application.layout.legend import LayoutFeatures
from linguary.application.layout.review import ReviewEntry
from linguary.application.layout.who_is_who import WhoEntry
from linguary.application.ports.epub import EpubReadRequest, EpubWriteRequest
from linguary.domain import (
    BeforeYouReadEntry,
    BlockProcessingResult,
    BlockTreatment,
    ConceptType,
    LearningMaterial,
)
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
_LEGEND = (
    "Абзац оригинала всегда идёт первым.",
    "Транскрипция дана в косых чертах. "
    "UK и US — британское и американское произношение. "
    "Ключ к знакам — на следующей странице.",
)
_IPA = (
    IpaSymbol("ʊ", "foot /fʊt/", "краткое «у»"),
    IpaSymbol("e", "bed /bed/", "краткое «э»"),
)
_SUMMARY = "Alice follows the rabbit."
_NOTES_SUMMARY = "Summary of Notes."
_BYR_EXPRESSION = "Curiouser and curiouser"
_BYR_EXPLANATION = "Алиса нарочно говорит неправильно."
_SENTINEL = "SHOULD-NOT-APPEAR"


def test_legend_and_ipa_key_in_spine_and_nav(tmp_path: Path) -> None:
    """Legend then the IPA key follow the leading front matter, in the spine and the nav."""
    path = _export(tmp_path, "full")
    hrefs = spine_hrefs(path)
    legend = _index(hrefs, "legend.xhtml")
    ipa = _index(hrefs, "ipa-key.xhtml")
    assert _index(hrefs, "cover.xhtml") < _index(hrefs, "title.xhtml") < legend < ipa
    assert ipa < _index(hrefs, "chapter1.xhtml")
    assert _toc(path) == list(hrefs)

    legend_root = _document(path, "legend.xhtml")
    paragraphs = ["".join(node.itertext()) for node in elements(legend_root, "p")]
    assert paragraphs == list(_LEGEND)
    link = _one_link(legend_root, "Ключ к знакам")
    assert link.get("href", "").endswith("ipa-key.xhtml#ipa-key")
    assert _one_link(_document(path, "pronunciation-sources.xhtml"), "Ключ к знакам").get(
        "href", ""
    ).endswith("ipa-key.xhtml#ipa-key")
    # Bidirectional link: ipa-key.xhtml -> pronunciation-sources.xhtml + linear="no" on sources spine itemref.
    ipa_root = _document(path, "ipa-key.xhtml")
    ipa_text = "".join(ipa_root.itertext())
    assert "Слова только с произношением (без перевода)" in ipa_text
    assert "Произношение:" not in ipa_text
    assert "a, b, c" not in ipa_text
    assert _one_link(ipa_root, "Источники транскрипций и лицензии").get(
        "href", ""
    ).endswith("pronunciation-sources.xhtml#pronunciation-sources")
    from export_pipeline import package_of

    opf = package_of(path)
    manifest_by_id = {
        el.get("id"): el.get("href")
        for el in opf.iter()
        if el.tag.rpartition("}")[2] == "item"
    }
    sources_itemrefs = [
        el
        for el in opf.iter()
        if el.tag.rpartition("}")[2] == "itemref"
        and (manifest_by_id.get(el.get("idref")) or "").endswith("pronunciation-sources.xhtml")
    ]
    assert len(sources_itemrefs) == 1
    assert sources_itemrefs[0].get("linear") == "no"

    empty = _export(tmp_path, "no-legend", legend=())
    empty_hrefs = spine_hrefs(empty)
    assert not any(href.endswith("legend.xhtml") for href in empty_hrefs)
    assert "Как устроена эта книга" not in _toc_titles(empty)
    assert _index(empty_hrefs, "cover.xhtml") < _index(empty_hrefs, "title.xhtml") < _index(empty_hrefs, "ipa-key.xhtml")
    assert _index(empty_hrefs, "ipa-key.xhtml") < _index(empty_hrefs, "chapter1.xhtml")
    assert _toc(empty) == list(empty_hrefs)


def test_ipa_key_page_only_used_symbols(tmp_path: Path) -> None:
    """The key page lists the given signs in the given order and no others."""
    path = _export(tmp_path, "symbols")
    page = _document(path, "ipa-key.xhtml")
    rows = [
        row
        for row in elements(page, "tr")
        if any(cell.tag.rpartition("}")[2] == "td" for cell in row)
    ]
    cells = [
        tuple("".join(cell.itertext()) for cell in row if row_tag(cell) == "td")
        for row in rows
    ]

    assert cells == [
        ("ʊ", "foot /fʊt/", "краткое «у»"),
        ("e", "bed /bed/", "краткое «э»"),
    ]
    text = "".join(page.itertext())
    assert "θ" not in text
    assert "Cheshire" not in text
    assert "твёрдое «ч»" not in text
    assert "Здесь только знаки, которые встречаются в этой книге." in text


def test_ipa_key_omitted_when_no_ipa(tmp_path: Path) -> None:
    """No IPA tuple means no key document, no nav entry, and no link to it."""
    path = _export(tmp_path, "no-ipa", ipa_key=())
    hrefs = spine_hrefs(path)
    assert any(href.endswith("legend.xhtml") for href in hrefs)
    assert not any("ipa-key" in href for href in hrefs)
    assert "Ключ к транскрипции" not in _toc_titles(path)
    assert _toc(path) == list(hrefs)
    legend = "".join(_document(path, "legend.xhtml").itertext())
    assert "Ключ к знакам — на следующей странице." in legend
    assert _links_to_ipa(path) == []
    sources = _document(path, "pronunciation-sources.xhtml")
    assert "Ключ к знакам" not in "".join(sources.itertext())


def test_chapter_front_order(tmp_path: Path) -> None:
    """One front section, in order, and only on a content chapter that has something to say."""
    path = _export(
        tmp_path,
        "front",
        feature_sections=frozenset({"before_you_read", "review"}),
    )
    chapter = _chapter_section(_document(path, "chapter2.xhtml"))
    assert "lg-unit" in (chapter[0].get("class") or "").split()
    assert [node.text for node in elements(chapter[0], "h1")] == ["Chapter Two"]
    assert chapter[1].get("class") == "lg-front"
    front = chapter[1]
    assert [child.get("class") for child in front] == [
        "linguary-previously",
        "lg-review",
        "linguary-before-you-read",
    ]
    previously, review, before = list(front)
    assert previously.tag.rpartition("}")[2] == "aside"
    assert _heading(elements(previously, "h2")[0]) == "Previously in Chapter One"
    assert "".join(elements(previously, "p")[0].itertext()) == _SUMMARY
    chapter_text = "".join(chapter.itertext())
    assert "Кто есть кто" not in chapter_text
    assert "the Mouse" not in chapter_text
    review_text = "".join(review.itertext())
    assert "Повторим" in review_text
    assert "tired" in review_text and "устала" in review_text and "(гл. I)" in review_text
    before_text = "".join(before.itertext())
    assert "Before You Read" in before_text
    assert _BYR_EXPRESSION in before_text
    assert _BYR_EXPLANATION in before_text

    a2_path = _export(tmp_path, "front-a2", feature_sections=frozenset({"review"}))
    a2_chapter = _chapter_section(_document(a2_path, "chapter2.xhtml"))
    a2_front = a2_chapter[1]
    assert [child.get("class") for child in a2_front] == [
        "linguary-previously",
        "lg-review",
    ]
    assert "Before You Read" not in "".join(a2_chapter.itertext())

    hidden = _export(
        tmp_path,
        "front-no-review",
        feature_sections=frozenset({"before_you_read"}),
    )
    hidden_front = _chapter_section(_document(hidden, "chapter2.xhtml"))[1]
    assert [child.get("class") for child in hidden_front] == [
        "linguary-previously",
        "linguary-before-you-read",
    ]
    assert "Повторим" not in "".join(hidden_front.itertext())

    third_root = _document(path, "chapter3.xhtml")
    assert not _fronts(third_root)
    third_text = "".join(third_root.itertext())
    assert "Pat" not in third_text
    assert "Previously" not in third_text
    assert "Повторим" not in third_text
    assert "Before You Read" not in third_text
    assert "the Mouse" not in third_text

    assert any(href.endswith("title.xhtml") for href in spine_hrefs(path))
    for name in ("cover.xhtml", "title.xhtml", "chapter1.xhtml", "notes.xhtml"):
        root = _document(path, name)
        assert not _fronts(root)
        text = "".join(root.itertext())
        assert "Previously" not in text
        assert "Before You Read" not in text
        assert _SENTINEL not in text
    notes = "".join(_document(path, "notes.xhtml").itertext())
    assert _NOTES_SUMMARY not in notes
    whole = "".join(
        "".join(root.itertext()) for root in documents_of(path).values()
    )
    assert _SENTINEL not in whole


def test_book_who_is_who_at_end(tmp_path: Path) -> None:
    """The book list follows the last chapter and stays ahead of the sources page."""
    path = _export(tmp_path, "who")
    hrefs = spine_hrefs(path)
    who = _index(hrefs, "who-is-who.xhtml")
    assert _index(hrefs, "chapter3.xhtml") < who < _index(hrefs, "pronunciation-sources.xhtml")
    assert who == len(hrefs) - 2
    assert hrefs[-1].endswith("pronunciation-sources.xhtml")
    assert _toc(path) == list(hrefs)
    page = _document(path, "who-is-who.xhtml")
    text = "".join(page.itertext())
    assert _heading(elements(page, "h1")[0]) == "Кто есть кто"
    assert [_heading(node) for node in elements(page, "h2")] == ["Персонажи", "Места"]
    assert text.index("Alice") < text.index("the Mouse") < text.index("Pat") < text.index("Cheshire")
    assert "Впервые в гл. I." in text
    assert "Впервые в гл. II." in text
    assert "Впервые в гл. III." in text
    assert "Девочка." in text
    assert all(node.get("class") != "lg-method" for node in elements(page, "span"))
    assert "вольный перевод" not in text
    mouse = next(node for node in elements(page, "li") if "the Mouse" in "".join(node.itertext()))
    assert "вольный перевод" not in "".join(mouse.itertext())

    empty = _export(tmp_path, "no-who", who=())
    empty_hrefs = spine_hrefs(empty)
    assert not any("who-is-who" in href for href in empty_hrefs)
    assert "Кто есть кто" not in _toc_titles(empty)
    assert empty_hrefs[-1].endswith("pronunciation-sources.xhtml")
    assert _index(empty_hrefs, "chapter3.xhtml") == len(empty_hrefs) - 2


def test_export_passes_builtin_checks(tmp_path: Path) -> None:
    """The book that carries these pages passes the writer's own verifier."""
    path = _export(tmp_path, "checked")
    hrefs = spine_hrefs(path)
    assert any(href.endswith("legend.xhtml") for href in hrefs)
    assert any(href.endswith("ipa-key.xhtml") for href in hrefs)
    assert any(href.endswith("who-is-who.xhtml") for href in hrefs)
    assert public_verify is verify_exported_epub
    assert verify_exported_epub(path, expected_spine=hrefs) == ()


def test_wp5_legend_includes_neutral_english_example_when_translation_or_notes_present(
    tmp_path: Path,
) -> None:
    """WP5.5: legend.xhtml includes a compact book-neutral mini-example when has_translation/has_notes and source == 'en'."""
    path = _export(tmp_path, "legend-example", has_translation=True, has_notes=True)
    legend_root = _document(path, "legend.xhtml")
    units = [node for node in elements(legend_root, "div") if "lg-unit" in (node.get("class") or "").split()]
    assert len(units) == 1
    src = [node for node in elements(units[0], "p") if node.get("class") == "lg-src"]
    tr = [node for node in elements(units[0], "p") if node.get("class") == "lg-tr"]
    terms = [node for node in elements(units[0], "span") if node.get("class") == "lg-term"]
    assert len(src) == 1 and src[0].get("lang") == "en"
    assert len(tr) == 1 and tr[0].get("lang") == "ru"
    # Default `_export` has `has_standalone_ipa=True`, so the example adds `mysterious` + `Произношение:`.
    assert len(terms) == 2
    assert len(elements(units[0], "li")) == 3
    assert verify_exported_epub(path, expected_spine=spine_hrefs(path)) == ()

    # Without standalone IPA, the example keeps only the two regular note items.
    no_ipa_path = _export(
        tmp_path,
        "legend-example-no-ipa",
        has_translation=True,
        has_notes=True,
        has_standalone_ipa=False,
    )
    no_ipa_root = _document(no_ipa_path, "legend.xhtml")
    no_ipa_units = [
        node for node in elements(no_ipa_root, "div") if "lg-unit" in (node.get("class") or "").split()
    ]
    assert len(no_ipa_units) == 1
    no_ipa_terms = [
        node for node in elements(no_ipa_units[0], "span") if node.get("class") == "lg-term"
    ]
    assert len(no_ipa_terms) == 1
    assert len(elements(no_ipa_units[0], "li")) == 2
    assert verify_exported_epub(no_ipa_path, expected_spine=spine_hrefs(no_ipa_path)) == ()


def test_ipa_key_omits_standalone_note_when_no_standalone_ipa(tmp_path: Path) -> None:
    """A book with `has_ipa=True, has_standalone_ipa=False` omits `_IPA_STANDALONE_NOTE` from `ipa-key.xhtml`."""
    path = _export(
        tmp_path,
        "ipa-no-standalone",
        has_ipa=True,
        has_standalone_ipa=False,
    )
    ipa_root = _document(path, "ipa-key.xhtml")
    ipa_text = "".join(ipa_root.itertext())
    assert "Здесь только знаки, которые встречаются в этой книге." in ipa_text
    assert "Слова только с произношением" not in ipa_text
    assert "Произношение:" not in ipa_text
    assert verify_exported_epub(path, expected_spine=spine_hrefs(path)) == ()


def test_english_help_legend_and_uk_grouped_ipa_key_export_end_to_end(tmp_path: Path) -> None:
    """Writer forwards `english_help`, `has_translation`, `has_standalone_ipa`, and `ipa_variants` to legend and IPA key."""
    from linguary.adapters.epub.writer import _XML_LANG
    from linguary.application.layout.ipa_reference import IPA_GROUP_LABELS, IPA_REFERENCE

    uk_subset = tuple(
        item
        for item in IPA_REFERENCE
        if item.symbol in {"ɪ", "i", "ɒ", "iː", "əʊ", "tʃ", "ˈ"}
    )
    path = _export(
        tmp_path,
        "english-help-uk",
        ipa_key=uk_subset,
        has_translation=False,
        has_notes=True,
        has_ipa=True,
        has_standalone_ipa=True,
        english_help=True,
        ipa_variants=frozenset({"uk"}),
    )
    legend_root = _document(path, "legend.xhtml")
    assert [node for node in elements(legend_root, "p") if node.get("class") == "lg-tr"] == []
    en_notes = [
        node
        for node in elements(legend_root, "p")
        if node.get("lang") == "en"
        and node.get(_XML_LANG) == "en"
        and node.get("class") != "lg-src"
    ]
    assert "".join(en_notes[0].itertext()) == "weak, soft, hard to see"
    ipa_refs = [
        span
        for span in elements(legend_root, "span")
        if "lg-example-ref-ipa" in set((span.get("class") or "").split())
    ]
    assert ipa_refs == []
    ipa_groups = [
        li
        for li in elements(legend_root, "li")
        if "lg-ipa-group" in set((li.get("class") or "").split())
    ]
    assert len(ipa_groups) == 1
    assert "".join(ipa_groups[0].itertext()) == "mysterious /mɪˈstɪərɪəs/"

    ipa_root = _document(path, "ipa-key.xhtml")
    group_rows = [row for row in elements(ipa_root, "tr") if row.get("class") == "lg-key-group"]
    assert ["".join(row.itertext()) for row in group_rows] == [
        label for _, label in IPA_GROUP_LABELS
    ]
    ipa_text = "".join(ipa_root.itertext())
    assert "буква r на конце слова и перед согласными обычно не произносится" in ipa_text
    assert "в US" not in ipa_text
    assert "(UK)" not in ipa_text
    assert verify_exported_epub(path, expected_spine=spine_hrefs(path)) == ()


def test_legend_honesty_drops_unrendered_chapter_sections_and_keeps_rendered_previously(
    tmp_path: Path,
) -> None:
    """`legend.xhtml` mentions `Previously in…` iff at least one rendered chapter contains `.linguary-previously`."""
    from linguary.application.layout.legend import legend_lines

    source = build_epub(
        tmp_path / "honest-legend-source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1><p>Alice waited quietly.</p>",
                title="Chapter One",
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1><p>Alice stepped forward.</p>",
                title="Chapter Two",
            ),
        },
        toc=[
            ("chapter1.xhtml", "Chapter One"),
            ("chapter2.xhtml", "Chapter Two"),
        ],
    )
    document = EbookLibEpubReader().read(
        EpubReadRequest(book_id="book-honest", source_path=str(source), target_language="ru")
    ).document
    ch1, ch2 = document.ordered_sections
    features_with_tr = LayoutFeatures(
        has_translation=True,
        has_notes=False,
        labels=frozenset(),
        has_ipa=False,
        has_poems=False,
        has_speakers=False,
        sections=frozenset({"previously", "before_you_read"}),
    )
    layout_with_tr = BookLayout(
        chapters={
            ch1.id: _chapter(ch1.id, 1),
            ch2.id: _chapter(ch2.id, 2),
        },
        legend=legend_lines(features_with_tr),
        ipa_key=(),
        who_is_who=(),
        features=features_with_tr,
    )

    # 1. Full export with chapter 1 summary: chapter 2 renders `.linguary-previously` and legend keeps `Previously in…`
    #    while dropping unrendered `Before You Read`.
    full_path = tmp_path / "honest-full.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(full_path),
            source_epub_path=str(source),
            learning_materials={ch1.id: _material(ch1.id, summary=_SUMMARY)},
            layout=layout_with_tr,
        )
    )
    assert verify_exported_epub(full_path, expected_spine=spine_hrefs(full_path)) == ()
    ch2_asides = [
        el for el in elements(_document(full_path, "chapter2.xhtml"), "aside")
        if el.get("class") == "linguary-previously"
    ]
    assert len(ch2_asides) == 1
    full_legend = "".join(_document(full_path, "legend.xhtml").itertext())
    assert "«Previously in…»" in full_legend
    assert "«Before You Read»" not in full_legend

    # 2. Export with empty `learning_materials` (e.g., direct writer / structure_only):
    #    no chapter renders `.linguary-previously`, so legend strips `Previously in…` while keeping translation line.
    empty_materials_path = tmp_path / "honest-empty-materials.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(empty_materials_path),
            source_epub_path=str(source),
            learning_materials={},
            layout=layout_with_tr,
        )
    )
    assert verify_exported_epub(empty_materials_path, expected_spine=spine_hrefs(empty_materials_path)) == ()
    assert not any(
        el.get("class") == "linguary-previously"
        for el in elements(_document(empty_materials_path, "chapter2.xhtml"), "aside")
    )
    stripped_legend = "".join(_document(empty_materials_path, "legend.xhtml").itertext())
    assert "«Previously in…»" not in stripped_legend
    assert "«Before You Read»" not in stripped_legend
    assert "Строка с линией слева" in stripped_legend

    # 3. `structure_only`-like layout where `previously` was the ONLY feature: legend.xhtml is omitted altogether.
    only_prev_features = LayoutFeatures(
        has_translation=False,
        has_notes=False,
        labels=frozenset(),
        has_ipa=False,
        has_poems=False,
        has_speakers=False,
        sections=frozenset({"previously"}),
    )
    only_prev_layout = BookLayout(
        chapters={ch1.id: _chapter(ch1.id, 1), ch2.id: _chapter(ch2.id, 2)},
        legend=legend_lines(only_prev_features),
        ipa_key=(),
        who_is_who=(),
        features=only_prev_features,
    )
    structure_only_path = tmp_path / "honest-structure-only.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(structure_only_path),
            source_epub_path=str(source),
            learning_materials={},
            layout=only_prev_layout,
        )
    )
    hrefs = spine_hrefs(structure_only_path)
    assert verify_exported_epub(structure_only_path, expected_spine=hrefs) == ()
    assert not any(href.endswith("legend.xhtml") for href in hrefs)


def row_tag(node) -> str:
    return node.tag.rpartition("}")[2]


def _export(
    tmp_path: Path,
    name: str,
    *,
    legend: tuple[str, ...] | None = None,
    ipa_key: tuple[IpaSymbol, ...] | None = None,
    who: tuple[WhoEntry, ...] | None = None,
    feature_sections: frozenset[str] = frozenset({"before_you_read"}),
    has_translation: bool = False,
    has_notes: bool = False,
    has_ipa: bool = True,
    has_standalone_ipa: bool = True,
    english_help: bool = False,
    ipa_variants: frozenset[str] = frozenset(),
) -> Path:
    """Import a small book and export it with an explicit layout."""
    source = build_epub(
        tmp_path / f"{name}-source.epub",
        documents={
            "cover.xhtml": xhtml_document("<h1>Cover</h1>", title="Cover"),
            "title.xhtml": xhtml_document("<h1>Title Page</h1>", title="Title Page"),
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1><p>Alice waited in the queue.</p>",
                title="Chapter One",
            ),
            "notes.xhtml": xhtml_document(
                "<h1>Notes</h1>"
                '<aside epub:type="footnote" id="fn1"><p>A plain face.</p></aside>',
                title="Notes",
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1><p>Curiouser and curiouser cried Alice.</p>",
                title="Chapter Two",
            ),
            "chapter3.xhtml": xhtml_document(
                "<h1>Chapter Three</h1><p>The cat vanished.</p>",
                title="Chapter Three",
            ),
        },
        toc=[
            ("cover.xhtml", "Cover"),
            ("title.xhtml", "Title Page"),
            ("chapter1.xhtml", "Chapter One"),
            ("notes.xhtml", "Notes"),
            ("chapter2.xhtml", "Chapter Two"),
            ("chapter3.xhtml", "Chapter Three"),
        ],
    )
    imported = EbookLibEpubReader().read(
        EpubReadRequest(book_id=f"book-{name}", source_path=str(source), target_language="ru")
    )
    document = imported.document
    sections = {section.title: section for section in document.ordered_sections}
    queue = next(block for block in sections["Chapter One"].ordered_blocks if "queue" in block.text)
    start = queue.text.index("queue")
    evidence = PronunciationEvidence(
        source_id="ipa-dict",
        source_version=SOURCE_VERSION,
        entry_id="en_UK.txt:1:queue",
        sense_id=None,
        part_of_speech=None,
        dictionary_form="queue",
        dictionary_ipa="kjuː",
        attribution="IPA-Dict",
        kind="lexicon_form",
        license_id="GPL-3.0",
        source_uri=(
            "https://raw.githubusercontent.com/open-dict-data/ipa-dict/"
            f"{SNAPSHOT}/data/en_UK.txt"
        ),
    )
    assistance = PronunciationAssistance(
        SourceAnchor(queue.id, start, start + len("queue"), "queue"),
        "queue",
        "kjuː",
        "uk",
        "ph-queue",
        evidence,
    )
    materials = {
        sections["Cover"].id: _material(sections["Cover"].id, summary="Cover summary."),
        sections["Title Page"].id: _material(sections["Title Page"].id, summary="Title summary."),
        sections["Chapter One"].id: _material(sections["Chapter One"].id, summary=_SUMMARY),
        sections["Notes"].id: _material(
            sections["Notes"].id,
            summary=_NOTES_SUMMARY,
            before=(( "note idiom", "оборот примечаний"),),
        ),
        sections["Chapter Two"].id: _material(
            sections["Chapter Two"].id,
            summary="",
            before=((_BYR_EXPRESSION, _BYR_EXPLANATION),),
        ),
        sections["Chapter Three"].id: _material(sections["Chapter Three"].id, summary=""),
    }
    sentinel = _who("SHOULD-NOT-APPEAR", "Нет", ConceptType.PERSON, "Служебный.", None, 1)
    chapters = {
        sections["Cover"].id: _chapter(sections["Cover"].id, None, who=(sentinel,)),
        sections["Title Page"].id: _chapter(sections["Title Page"].id, None),
        sections["Chapter One"].id: _chapter(sections["Chapter One"].id, 1),
        sections["Notes"].id: _chapter(
            sections["Notes"].id,
            None,
            who=(sentinel,),
            review=(ReviewEntry("SHOULD-NOT-REVIEW", "нет", 1),),
        ),
        sections["Chapter Two"].id: _chapter(
            sections["Chapter Two"].id,
            2,
            who=(
                _who("the Mouse", "Мышь", ConceptType.PERSON, "Зверёк в воде.", None, 2),
                _who(
                    "Cheshire",
                    "Чешир",
                    ConceptType.PLACE,
                    "Графство на северо-западе Англии.",
                    "вольный перевод",
                    2,
                ),
            ),
            review=(ReviewEntry("tired", "устала", 1),),
        ),
        sections["Chapter Three"].id: _chapter(
            sections["Chapter Three"].id,
            3,
            who=(_who("Pat", "Пат", ConceptType.PERSON, "Слуга кролика.", None, 3),),
        ),
    }
    book_who = (
        _who("Alice", "Алиса", ConceptType.PERSON, "Девочка.", None, 1),
        _who("the Mouse", "Мышь", ConceptType.PERSON, "Зверёк в воде.", None, 2),
        _who("Pat", "Пат", ConceptType.PERSON, "Слуга кролика.", None, 3),
        _who(
            "Cheshire",
            "Чешир",
            ConceptType.PLACE,
            "Графство на северо-западе Англии.",
            "вольный перевод",
            2,
        ),
    )
    layout = BookLayout(
        chapters=chapters,
        legend=_LEGEND if legend is None else legend,
        ipa_key=_IPA if ipa_key is None else ipa_key,
        who_is_who=book_who if who is None else who,
        features=LayoutFeatures(
            has_translation,
            has_notes,
            frozenset(),
            has_ipa,
            False,
            False,
            feature_sections,
            ipa_variants=ipa_variants,
            has_standalone_ipa=has_standalone_ipa,
            english_help=english_help,
        ),
    )
    target = tmp_path / f"{name}.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(target),
            source_epub_path=str(source),
            block_results={
                queue.id: BlockProcessingResult(
                    queue.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(assistance,),
                )
            },
            learning_materials=materials,
            layout=layout,
        )
    )
    return target


def _material(
    section_id: str,
    *,
    summary: str,
    before: tuple[tuple[str, str], ...] = (),
) -> LearningMaterial:
    return LearningMaterial.for_chapter(
        section_id=section_id,
        before_you_read=tuple(
            BeforeYouReadEntry(expression, explanation) for expression, explanation in before
        ),
        chapter_summary=summary,
        language_notes=(),
    )


def _who(
    source: str,
    translation: str,
    kind: ConceptType,
    description: str,
    name_method: str | None,
    first_chapter: int,
) -> WhoEntry:
    return WhoEntry(source, translation, kind, description, name_method, first_chapter)


def _chapter(
    section_id: str,
    number: int | None,
    *,
    who: tuple[WhoEntry, ...] = (),
    review: tuple[ReviewEntry, ...] = (),
) -> ChapterLayout:
    return ChapterLayout(section_id, number, {}, who, review)


def _document(path: Path, suffix: str):
    href = next(item for item in spine_hrefs(path) if item.endswith(suffix))
    return documents_of(path)[f"OEBPS/{href}"]


def _index(hrefs: tuple[str, ...], suffix: str) -> int:
    return next(index for index, href in enumerate(hrefs) if href.endswith(suffix))


def _toc_nav(path: Path):
    nav = documents_of(path)["OEBPS/nav.xhtml"]
    return next(
        node
        for node in elements(nav, "nav")
        if "toc" in (node.get(_EPUB_TYPE) or "").split()
    )


def _toc(path: Path) -> list[str]:
    return [node.get("href", "") for node in elements(_toc_nav(path), "a")]


def _toc_titles(path: Path) -> str:
    return "".join("".join(node.itertext()) for node in elements(_toc_nav(path), "a"))


def _one_link(root, text: str):
    found = [node for node in elements(root, "a") if node.text == text]
    assert len(found) == 1
    return found[0]


def _links_to_ipa(path: Path) -> list[str]:
    return [
        node.get("href", "")
        for root in documents_of(path).values()
        for node in elements(root, "a")
        if "ipa-key" in node.get("href", "")
    ]


def _chapter_section(root):
    return next(node for node in elements(root, "section") if node.get(_EPUB_TYPE) == "chapter")


def _fronts(root) -> list:
    return [
        node
        for node in elements(root, "section")
        if "lg-front" in (node.get("class") or "").split()
    ]


def _heading(node) -> str:
    return "".join(node.itertext())
