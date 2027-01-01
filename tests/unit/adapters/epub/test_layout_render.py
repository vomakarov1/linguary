"""Reading units in the EPUB chapter: one part, its translation, its notes."""

from __future__ import annotations

import re
from pathlib import Path

from lxml import etree
import pytest

from linguary.adapters.epub.writer import (
    _STYLESHEET,
    _ExportWarnings,
    _OpaqueSource,
    _render_chapters,
)
from linguary.application.layout.book import BookLayout, ChapterLayout
from linguary.application.layout.legend import LayoutFeatures
from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.units import LayoutUnit, NumberedNote
from linguary.application.ports.epub import EpubWriteRequest
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    InlineAnnotation,
    InlineAnnotationType,
    SourceReference,
)
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.learning import FragmentAssistance

_XHTML = "http://www.w3.org/1999/xhtml"
_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
_GUIDE = "IPA — международная фонетическая транскрипция"
_UNPREPARED = "Помощь пока не подготовлена."


def _block(
    text: str,
    *,
    block_id: str = "block-1",
    block_type: BlockType = BlockType.PARAGRAPH,
    order: int = 0,
    annotations: tuple[InlineAnnotation, ...] = (),
    attributes: dict[str, str] | None = None,
    parent_id: str | None = None,
    section_id: str = "sec-1",
) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id=section_id,
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter.xhtml", structural_path=f"/body/*[{order + 1}]"
        ),
        inline_annotations=annotations,
        parent_id=parent_id,
        attributes=attributes or {},
    )


def _note(
    number: int | None,
    body: tuple[str, ...],
    *,
    marker_end: int | None,
    labels: tuple[str, ...] = (),
    term: str | None = None,
    ipa: str | None = None,
    variant: str | None = None,
) -> NumberedNote:
    return NumberedNote(
        number,
        LayoutNote(
            labels=labels,
            term=term,
            ipa=ipa,
            variant=variant,
            body=body,
            marker_end=marker_end,
            origin="language_note",
            difficulty_kinds=(),
        ),
    )


def _unit(
    block: DocumentBlock,
    *,
    start: int = 0,
    end: int | None = None,
    translation: str | None = None,
    speaker: str | None = None,
    notes: tuple[NumberedNote, ...] = (),
    continues: bool = False,
    ends_paragraph: bool = True,
    lines: bool = False,
) -> LayoutUnit:
    return LayoutUnit(
        block_id=block.id,
        start=start,
        end=len(block.text) if end is None else end,
        translation=translation,
        speaker=speaker,
        notes=notes,
        continues=continues,
        ends_paragraph=ends_paragraph,
        lines=lines or block.type is BlockType.POEM,
    )


def _layout(section: DocumentSection, units: dict[str, tuple[LayoutUnit, ...]]) -> BookLayout:
    return BookLayout(
        chapters={
            section.id: ChapterLayout(
                section_id=section.id,
                number=1,
                units=units,
                who_is_who=(),
                review=(),
            )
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
            sections=frozenset(),
        ),
    )


def _chapter(*blocks: DocumentBlock, layout: BookLayout | None = None, results=None):
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=blocks,
    )
    document = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Story"),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    request = EpubWriteRequest(
        document=document,
        target_path="unused.epub",
        block_results=results or {},
        layout=layout,
    )
    rendered = _render_chapters(
        request, opaque=_OpaqueSource(None), warnings=_ExportWarnings()
    )
    return rendered[0].root


def _elements(root, tag: str) -> list[etree._Element]:
    return [node for node in root.iter() if node.tag == f"{{{_XHTML}}}{tag}"]


def _classes(node: etree._Element) -> set[str]:
    return set((node.get("class") or "").split())


def _units(root) -> list[etree._Element]:
    return [node for node in _elements(root, "div") if "lg-unit" in _classes(node)]


def _plain(node: etree._Element) -> str:
    """Element text without marker digits."""
    chunks: list[str] = []

    def walk(element: etree._Element) -> None:
        if element.tag == f"{{{_XHTML}}}sup":
            return
        if element.text:
            chunks.append(element.text)
        for child in element:
            walk(child)
            if child.tail:
                chunks.append(child.tail)

    walk(node)
    return "".join(chunks)


def _text_before(node: etree._Element, marker: etree._Element) -> str:
    """Text of `node` before `marker`, not including the marker's own text."""
    chunks: list[str] = []

    def walk(element: etree._Element) -> bool:
        if element is marker:
            return True
        if element.text:
            chunks.append(element.text)
        for child in element:
            if walk(child):
                return True
            if child.tail:
                chunks.append(child.tail)
        return False

    walk(node)
    return "".join(chunks)


def _source(unit: etree._Element) -> etree._Element:
    return next(node for node in _elements(unit, "p") if "lg-src" in _classes(node))


def test_no_fragment_frames_or_part_labels() -> None:
    """Parts of one paragraph are units, without frames or Part labels."""
    text = "First half of the sentence. Second half of the sentence."
    block = _block(
        text,
        attributes={"split_group": "paragraph", "split_index": "2", "split_total": "2"},
    )
    cut = text.index(" Second")
    root = _chapter(
        block,
        layout=_layout(
            DocumentSection(
                id="sec-1",
                document_id="book-1",
                title="Chapter One",
                order=0,
                source_resource_path="chapter.xhtml",
                blocks=(block,),
            ),
            {
                block.id: (
                    _unit(block, end=cut, translation="Первая.", ends_paragraph=False),
                    _unit(
                        block,
                        start=cut,
                        translation="Вторая.",
                        continues=True,
                        ends_paragraph=True,
                    ),
                )
            },
        ),
    )
    units = _units(root)
    assert [tuple(sorted(_classes(unit))) for unit in units] == [
        ("lg-end",) if False else ("lg-unit",),
        ("lg-cont", "lg-end", "lg-unit"),
    ]
    assert _classes(units[0]) == {"lg-unit"}
    assert [_plain(_source(unit)) for unit in units] == [
        "First half of the sentence.",
        "Second half of the sentence.",
    ]
    serialized = etree.tostring(root, encoding=str)
    assert "linguary-paragraph-fragment" not in serialized
    assert "linguary-fragment-label" not in serialized
    assert "Part " not in serialized
    assert "часть" not in serialized.lower()


def test_untranslated_paragraph_single_p() -> None:
    """A block without a layout is one source paragraph and has no translation."""
    text = "The traveller walked on. " * 40
    block = _block(text.strip())
    root = _chapter(block)
    units = _units(root)
    assert len(units) == 1
    sources = [node for node in _elements(units[0], "p") if "lg-src" in _classes(node)]
    translations = [node for node in _elements(units[0], "p") if "lg-tr" in _classes(node)]
    assert len(sources) == 1
    assert translations == []
    assert _plain(sources[0]) == block.text
    assert _elements(units[0], "ol") == []


def test_each_marker_links_to_note_of_its_unit() -> None:
    """Each digit points at the note in the same unit. Labels stay separate."""
    text = "Alice heard a tale and then saw the tail."
    block = _block(text, attributes={"anchor_ids": "para-1 extra-1"})
    tale_end = text.index("tale") + len("tale")
    tail_end = text.index("tail") + len("tail")
    cut = text.index(" saw")
    root = _chapter(
        block,
        layout=_layout(
            DocumentSection(
                id="sec-1",
                document_id="book-1",
                title="Chapter One",
                order=0,
                source_resource_path="chapter.xhtml",
                blocks=(block,),
            ),
            {
                block.id: (
                    _unit(
                        block,
                        end=cut,
                        translation="Алиса услышала историю",
                        speaker="Алиса",
                        ends_paragraph=False,
                        notes=(
                            _note(
                                1,
                                ("Мышь говорит об истории.",),
                                marker_end=tale_end,
                                labels=("Игра слов.", "Грамматика."),
                                term="tale",
                            ),
                        ),
                    ),
                    _unit(
                        block,
                        start=cut,
                        continues=True,
                        translation=None,
                        notes=(
                            _note(
                                1,
                                ("Алиса смотрит на хвост.",),
                                marker_end=tail_end,
                                term="tail",
                                ipa="teɪl",
                                variant="uk",
                            ),
                            _note(None, ("Говорит Алиса",), marker_end=None),
                        ),
                    ),
                )
            },
        ),
    )
    units = _units(root)
    assert units[0].get("id") == "para-1"
    assert [node.get("id") for node in _elements(units[0], "span") if node.get("id")] == [
        "extra-1"
    ]
    assert units[1].get("id") is None
    assert all(node.get("id") != "para-1" for node in units[1].iter())

    first_notes = _elements(_elements(units[0], "ol")[0], "li")
    assert len(first_notes) == 1
    kinds = [
        node.text
        for node in _elements(first_notes[0], "span")
        if "lg-kind" in _classes(node)
    ]
    assert kinds == ["Игра слов.", "Грамматика."]
    assert not any("," in (kind or "") for kind in kinds)
    source = _source(units[0])
    link = next(node for node in _elements(source, "a") if "lg-ref" in _classes(node))
    assert link.get("href") == f"#{first_notes[0].get('id')}"
    assert _elements(link, "sup")[0].text == "1"
    before = _text_before(source, link)
    assert before == text[:tale_end]
    assert _plain(source)[len(before):] == text[tale_end:cut]
    assert text[tale_end:cut].strip()
    translation = next(node for node in _elements(units[0], "p") if "lg-tr" in _classes(node))
    assert translation.get("lang") == "ru"
    assert not any("lg-speaker" in _classes(node) for node in _elements(translation, "span"))
    assert "Алиса услышала историю" in _plain(translation)
    tale = next(node for node in _elements(first_notes[0], "span") if "lg-term" in _classes(node))
    assert tale.text == "tale"
    assert tale.tail == " — "

    second_list = _elements(units[1], "ol")[0]
    assert second_list.get("lang") == "ru"
    (numbered,) = _elements(second_list, "li")
    second_aux = _elements(units[1], "ul")[0]
    assert "lg-notes-aux" in _classes(second_aux)
    assert second_aux.get("lang") == "ru"
    assert second_list.getnext() is second_aux
    (unnumbered,) = _elements(second_aux, "li")
    second_link = next(
        node for node in _elements(_source(units[1]), "a") if "lg-ref" in _classes(node)
    )
    assert second_link.get("href") == f"#{numbered.get('id')}"
    assert second_link.get("href") != f"#{first_notes[0].get('id')}"
    assert _elements(numbered, "span")[0].text == "1"
    assert "lg-num" in _classes(_elements(numbered, "span")[0])
    assert [node.text for node in _elements(numbered, "span") if "lg-term" in _classes(node)] == [
        "tail"
    ]
    term = next(node for node in _elements(numbered, "span") if "lg-term" in _classes(node))
    assert term.get("lang") == "en"
    assert term.tail == " "
    ipa = next(node for node in _elements(numbered, "span") if "lg-ipa" in _classes(node))
    assert ipa.text == "/teɪl/"
    assert ipa.tail == " (UK) — "
    assert "UK" in "".join(numbered.itertext())
    assert _elements(unnumbered, "span") == [] or all(
        "lg-num" not in _classes(node) for node in _elements(unnumbered, "span")
    )
    assert not any("lg-ref" in _classes(node) and node.get("href") == f"#{unnumbered.get('id')}"
                   for node in _elements(units[1], "a"))
    assert [child for child in units[1] if etree.QName(child).localname == "p"] == [
        _source(units[1])
    ]
    assert "Говорит Алиса" in "".join(unnumbered.itertext())


def test_notes_rendered_inline_with_footnote_number() -> None:
    """Parts of one note share the footnote number's line, joined by an em dash."""
    text = "Alice heard a tale."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    root = _chapter(
        block,
        layout=_layout(
            section,
            {
                block.id: (
                    _unit(
                        block,
                        notes=(
                            _note(
                                1,
                                ("история", "не хвост", "третья"),
                                marker_end=text.index("tale") + len("tale"),
                            ),
                        ),
                    ),
                )
            },
        ),
    )
    item = next(
        node
        for node in _elements(root, "li")
        if "lg-notes" in _classes(node.getparent())
    )
    assert [node for node in item if etree.QName(node).localname == "p"] == []
    parts = [
        node
        for node in item
        if etree.QName(node).localname == "span" and "lg-note-part" in _classes(node)
    ]
    assert [_plain(node) for node in parts] == ["история", "не хвост", "третья"]
    assert [node.tail for node in parts[:-1]] == [" — ", " — "]
    assert not parts[-1].tail
    number = next(node for node in _elements(item, "span") if "lg-num" in _classes(node))
    assert number.text == "1"
    assert _elements(item, "br") == []
    visible = re.sub(r"\s+", " ", "".join(item.itertext())).strip()
    assert visible.index("1") < visible.index("история — не хвост — третья")
    stylesheet = Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    assert ".lg-notes p" not in _STYLESHEET
    assert ".lg-note-part { display: inline; }" in re.sub(r"\s+", " ", _STYLESHEET)
    assert ".lg-notes p { display: inline; margin: 0; }" in re.sub(
        r"\s+", " ", stylesheet.read_text(encoding="utf-8")
    )


def test_no_unprepared_help_or_reference_prefix() -> None:
    """Unprepared help and the reference prefix are not printed on a note."""
    kept = _block("A curious phrase stays here.")
    other = _block("Another sentence without help.", block_id="block-2", order=1)
    anchor = SourceAnchor(other.id, 0, 7, "Another")
    assistance = FragmentAssistance(
        "difficulty", ("point",), "unresolved", None, (anchor,)
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(kept, other),
    )
    root = _chapter(
        kept,
        other,
        layout=_layout(
            section,
            {
                kept.id: (
                    _unit(
                        kept,
                        notes=(
                            _note(
                                1,
                                ("Языковая справка: короткое пояснение.",),
                                marker_end=len("A curious"),
                            ),
                            _note(2, (_UNPREPARED,), marker_end=len(kept.text)),
                        ),
                    ),
                )
            },
        ),
        results={
            other.id: BlockProcessingResult(
                other.id, BlockTreatment.READ_AS_IS, fragment_assistances=(assistance,)
            )
        },
    )
    text = "".join(root.itertext())
    assert "Языковая справка" not in text
    assert "короткое пояснение." in text
    assert _UNPREPARED not in text
    assert "↩" not in text
    assert _GUIDE not in text
    notes = [
        node
        for node in _elements(root, "li")
        if "lg-notes" in _classes(node.getparent())
    ]
    assert len(notes) == 1
    assert len([node for node in _elements(root, "a") if "lg-ref" in _classes(node)]) == 1


def test_no_footnote_epub_type_in_learning_layers() -> None:
    """Learning notes are list items. A source footnote may keep its type."""
    paragraph = _block("Nobody liked her face.")
    footnote = _block("", block_id="fn", order=1, block_type=BlockType.FOOTNOTE)
    inner = _block(
        "A plain face.",
        block_id="fn-p",
        order=2,
        parent_id=footnote.id,
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(paragraph, footnote, inner),
    )
    root = _chapter(
        paragraph,
        footnote,
        inner,
        layout=_layout(
            section,
            {
                paragraph.id: (
                    _unit(
                        paragraph,
                        translation="Никому не нравилось её лицо.",
                        notes=(_note(1, ("face — лицо",), marker_end=len(paragraph.text)),),
                    ),
                )
            },
        ),
    )
    learning = [
        node
        for node in root.iter()
        if _classes(node) & {"lg-unit", "lg-notes", "lg-tr", "lg-ref", "lg-src"}
    ]
    assert learning
    assert all(node.get(_EPUB_TYPE) != "footnote" for node in learning)
    aside = next(node for node in _elements(root, "aside"))
    assert aside.get(_EPUB_TYPE) == "footnote"
    assert "A plain face." in "".join(aside.itertext())


def test_stylesheet_no_generated_text_or_colors() -> None:
    """Learning CSS does not generate text, paint a color, or fill a background."""
    assert "::before" not in _STYLESHEET
    assert "::after" not in _STYLESHEET
    assert "content:" not in _STYLESHEET
    assert "background" not in _STYLESHEET
    colors = re.findall(r"(?<![\w-])color\s*:\s*([^;]+)", _STYLESHEET)
    assert colors
    assert {value.strip() for value in colors} == {"inherit"}
    assert not re.search(r"#[0-9a-fA-F]{3,8}", _STYLESHEET)


def test_stylesheet_typography_limits_and_page_breaks() -> None:
    """Type stays at least 0.85em, except the marker, and both break properties are set."""
    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    for sheet in (_STYLESHEET, web):
        marked = False
        for selector, body in re.findall(r"([^{}]+)\{([^}]+)\}", sheet):
            compact = re.sub(r"\s+", " ", body)
            for size in re.findall(r"font-size\s*:\s*([0-9.]+)em", body):
                value = float(size)
                if "sup" in selector or ".lg-num" in selector:
                    assert value == 0.7
                else:
                    assert value >= 0.85
            if ("sup" in selector or ".lg-num" in selector) and "font-size: 0.7em" in compact:
                assert "vertical-align: super" in compact
                assert re.search(r"line-height:\s*0(?:;|\s)", compact)
                marked = True
        assert marked
        assert re.search(r"\.lg-term\s*\{[^}]*font-weight\s*:\s*bold\s*;", sheet)
        assert re.search(r"\.lg-kind\s*\{[^}]*font-style\s*:\s*italic\s*;", sheet)
    assert "page-break-inside" in _STYLESHEET and "break-inside" in _STYLESHEET
    assert "page-break-before" in _STYLESHEET and "break-before" in _STYLESHEET
    assert "border-left" in _STYLESHEET
    assert re.search(r"(?<![\w-])border\s*:", _STYLESHEET) is None


def test_translation_block_visual_separation_geometry() -> None:
    """`.lg-tr` separates translation geometrically for e-ink in EPUB and web CSS without opacity."""
    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    for sheet in (_STYLESHEET, web):
        match = re.search(r"(?:^|\n)\.lg-tr\s*\{([^}]+)\}", sheet)
        assert match is not None
        body = match.group(1)
        compact = re.sub(r"\s+", " ", body)
        assert "margin: 0.55em 0 0 1.3em;" in compact
        assert "font-size: 0.88em;" in compact
        assert "padding-left: 0.7em;" in compact
        assert "border-left: 0.12em solid;" in compact
        assert "color: inherit;" in compact
        assert "hyphens: auto;" in compact
        assert "page-break-before: avoid;" in compact
        assert "break-before: avoid;" in compact
        assert "opacity" not in body.lower()


def test_inline_markup_preserved_across_parts() -> None:
    """Italic that crosses a cut survives in both parts. Anchors stay on the first."""
    text = "Hello bold world and a link."
    bold = InlineAnnotation(InlineAnnotationType.BOLD, text.index("bold"), text.index("bold") + 4)
    link_start = text.index("link")
    link = InlineAnnotation(
        InlineAnnotationType.LINK, link_start, link_start + 4, "https://example.com"
    )
    block = _block(
        text,
        annotations=(bold, link),
        attributes={"anchor_ids": "first-anchor second-anchor"},
    )
    cut = text.index("bold") + 2
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    root = _chapter(
        block,
        layout=_layout(
            section,
            {
                block.id: (
                    _unit(block, end=cut, ends_paragraph=False),
                    _unit(block, start=cut, continues=True),
                )
            },
        ),
    )
    units = _units(root)
    assert "".join(_plain(_source(unit)) for unit in units) == text
    assert _elements(_source(units[0]), "b")[0].text == "bo"
    assert _elements(_source(units[1]), "b")[0].text == "ld"
    source_link = _elements(_source(units[1]), "a")[0]
    assert source_link.get("href") == "https://example.com"
    assert source_link.text == "link"
    assert units[0].get("id") == "first-anchor"
    assert any(node.get("id") == "second-anchor" for node in units[0].iter())
    assert all(node.get("id") is None for node in units[1].iter() if node is not units[1])
    assert units[1].get("id") is None
    assert not any(node.get("id") for node in units[1].iter())


def test_poem_stanzas_preserved() -> None:
    """Poem lines keep their breaks, including the blank line between stanzas."""
    text = "How doth the little crocodile\nImprove his shining tail,\n\nAnd pour the waters\nOn every golden scale!"
    translation = "Как крокодил\nСвой хвост полирует,\n\nИ льёт воды\nНа каждую чешуйку!"
    block = _block(text, block_type=BlockType.POEM)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    root = _chapter(
        block,
        layout=_layout(section, {block.id: (_unit(block, translation=translation, lines=True),)}),
    )
    unit = _units(root)[0]
    source = _source(unit)
    translated = next(node for node in _elements(unit, "p") if "lg-tr" in _classes(node))

    def breaks(node: etree._Element) -> list[str]:
        names = [etree.QName(child).localname for child in node.iter()]
        return names

    assert breaks(source).count("br") == text.count("\n")
    assert breaks(translated).count("br") == translation.count("\n")
    source_children = [etree.QName(child).localname for child in source]
    translated_children = [etree.QName(child).localname for child in translated]
    assert source_children[source_children.index("br") + 1] == "br"
    assert translated_children[translated_children.index("br") + 1] == "br"
    assert _plain(source) == text.replace("\n", "")
    assert _plain(translated) == translation.replace("\n", "")
    assert "lg-poem" in _classes(unit)


def test_poem_unit_adds_lg_poem_class_and_stylesheet_rules() -> None:
    """`unit.lines=True` renders `.lg-poem` on `.lg-unit`, and both CSS files define poem spacing."""
    stanza_line = _block("Enter, stranger, but take heed", block_type=BlockType.PARAGRAPH)
    prose = _block("Harry looked at the doors.", block_id="prose-1", order=1)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(stanza_line, prose),
    )
    root = _chapter(
        stanza_line,
        prose,
        layout=_layout(
            section,
            {
                stanza_line.id: (_unit(stanza_line, translation="Войди, чужеземец, но остерегись", lines=True),),
                prose.id: (_unit(prose, lines=False),),
            },
        ),
    )
    units = _units(root)
    assert "lg-poem" in _classes(units[0])
    assert "lg-poem" not in _classes(units[1])

    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    for sheet in (_STYLESHEET, web):
        assert re.search(r"\.lg-poem\s*\{[^}]*margin-left\s*:\s*1\.2em\s*;", sheet)
        assert re.search(
            r"\.lg-unit\.lg-end\.lg-poem\s*\{[^}]*margin-bottom\s*:\s*0\.45em\s*;", sheet
        )


def test_heading_keeps_original_level() -> None:
    """A heading keeps h1–h6, or h2 when the level is unknown. It is not p.lg-src."""
    titled = _block(
        "Chapter One",
        block_id="heading",
        block_type=BlockType.HEADING,
        attributes={"tag": "h1", "anchor_ids": "chap extra"},
    )
    unknown = _block(
        "Untitled",
        block_id="unknown",
        block_type=BlockType.HEADING,
        order=1,
        attributes={"tag": "div"},
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(titled, unknown),
    )
    note = _note(None, ("Заголовок главы.",), marker_end=None)
    root = _chapter(
        titled,
        unknown,
        layout=_layout(
            section,
            {
                titled.id: (_unit(titled, translation="Глава первая.", notes=(note,)),),
                unknown.id: (_unit(unknown),),
            },
        ),
    )
    units = _units(root)
    heading = units[0]
    source = heading[0]
    assert heading.get("id") is None
    assert etree.QName(source).localname == "h1"
    assert "lg-src" not in _classes(source)
    assert source.get("id") == "chap"
    assert source.get("lang") == "en"
    assert source.text == "Chapter One"
    assert [node.get("id") for node in source if node.get("id")] == ["extra"]
    assert [etree.QName(child).localname for child in heading] == ["h1", "p", "ul"]
    translation = heading[1]
    assert "lg-tr" in _classes(translation)
    assert _plain(translation) == "Глава первая."
    notes = heading[2]
    assert "lg-notes-aux" in _classes(notes)
    assert "Заголовок главы." in _plain(notes)
    assert not any("lg-ref" in _classes(node) for node in _elements(notes, "a"))
    fallback = units[1][0]
    assert etree.QName(fallback).localname == "h2"
    assert "lg-src" not in _classes(fallback)
    assert fallback.text == "Untitled"
    assert not any("lg-src" in _classes(node) for node in root.iter())


def test_adjacent_markers_preserve_ascending_order_and_none_slots() -> None:
    """Markers sharing an offset keep ascending order in middle, end, inline, and anchor slots."""
    from linguary.adapters.epub.layout_render import _marker_link, _split_insert_group

    text = "Harry wore half-moon glasses and saw an owl."
    em_start = text.index("half-moon")
    em_end = em_start + len("half-moon")
    link_start = text.index("glasses")
    link_end = link_start + len("glasses")
    block = _block(
        text,
        annotations=(
            InlineAnnotation(InlineAnnotationType.EMPHASIS, em_start, em_end),
            InlineAnnotation(
                InlineAnnotationType.LINK,
                link_start,
                link_end,
                "https://example.com/glasses",
            ),
        ),
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    mid_offset = text.index("wore") + len("wore")
    em_offset = em_end
    link_offset = link_end
    tail_offset = text.index("saw") + len("saw")
    end_offset = len(text)
    notes = (
        _note(1, ("первая в тексте",), marker_end=mid_offset),
        _note(2, ("вторая в тексте",), marker_end=mid_offset),
        _note(3, ("первая в em",), marker_end=em_offset),
        _note(4, ("вторая в em",), marker_end=em_offset),
        _note(5, ("первая в ссылке",), marker_end=link_offset),
        _note(6, ("вторая в ссылке",), marker_end=link_offset),
        _note(7, ("первая в хвосте",), marker_end=tail_offset),
        _note(8, ("вторая в хвосте",), marker_end=tail_offset),
        _note(9, ("первая в конце",), marker_end=end_offset),
        _note(10, ("вторая в конце",), marker_end=end_offset),
    )
    root = _chapter(block, layout=_layout(section, {block.id: (_unit(block, notes=notes),)}))
    source = _source(_units(root)[0])

    refs = [node for node in _elements(source, "a") if "lg-ref" in _classes(node)]
    assert [_elements(ref, "sup")[0].text for ref in refs] == [str(n) for n in range(1, 11)]
    assert _plain(source) == text

    # Paired markers inside <em> stay inside <em> in ascending order with None tails where empty.
    em = _elements(source, "em")[0]
    em_refs = [node for node in _elements(em, "a") if "lg-ref" in _classes(node)]
    assert [_elements(ref, "sup")[0].text for ref in em_refs] == ["3", "4"]
    assert em_refs[-1].tail is None

    # Paired markers targeting an enclosing <a> are placed right after it, separated by <sup class="lg-ref-sep">,</sup>.
    ext_link = next(
        node for node in _elements(source, "a") if node.get("href") == "https://example.com/glasses"
    )
    assert _elements(ext_link, "a") == [ext_link]
    assert ext_link.tail is None
    next_one = ext_link.getnext()
    sep = next_one.getnext() if next_one is not None else None
    next_two = sep.getnext() if sep is not None else None
    assert next_one is not None and sep is not None and next_two is not None
    assert etree.QName(sep).localname == "sup"
    assert "lg-ref-sep" in _classes(sep)
    assert sep.text == "," and sep.tail is None
    assert [_elements(next_one, "sup")[0].text, _elements(next_two, "sup")[0].text] == ["5", "6"]
    assert next_one.tail is None
    assert next_two.tail == " and saw"

    # Before-text checks for every pair confirm exact positions (comma separator sits between pairs).
    assert _text_before(source, refs[0]) == "Harry wore"
    assert _text_before(source, refs[1]) == "Harry wore1,"
    assert _text_before(source, refs[6]) == "Harry wore1,2 half-moon3,4 glasses5,6 and saw"
    assert _text_before(source, refs[8]) == "Harry wore1,2 half-moon3,4 glasses5,6 and saw7,8 an owl."

    # Empty before/rest and None text/tail normalize to None rather than empty string "".
    parent = etree.Element(f"{{{_XHTML}}}p")
    child = etree.SubElement(parent, f"{{{_XHTML}}}em")
    child.text = None
    child.tail = None
    _split_insert_group(child, False, 0, [_marker_link(1, "n1"), _marker_link(2, "n2")])
    assert child.text is None
    assert [child[0].get("href"), child[1].get("href")] == ["#n1", "#n2"]
    assert child[0].tail is None
    assert child[1].tail is None

    _split_insert_group(child, True, 0, [_marker_link(3, "n3"), _marker_link(4, "n4")])
    assert child.tail is None
    after_one = child.getnext()
    after_two = after_one.getnext() if after_one is not None else None
    assert after_one is not None and after_two is not None
    assert [after_one.get("href"), after_two.get("href")] == ["#n3", "#n4"]
    assert after_one.tail is None
    assert after_two.tail is None


def test_adjacent_markers_in_anchor_without_tail_and_css_spacing_rule() -> None:
    """Enclosing anchor at end of slice without tail keeps None tails; CSS spaces adjacent refs."""
    text = "Click here."
    link_start = text.index("here")
    link_end = link_start + len("here")
    block = _block(
        text,
        annotations=(
            InlineAnnotation(
                InlineAnnotationType.LINK,
                link_start,
                link_end,
                "https://example.com",
            ),
        ),
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    # Slice ends right after the link so anchor.tail is None and position < length hits anchor slot.
    notes = (
        _note(1, ("первая",), marker_end=link_start + 2),
        _note(2, ("вторая",), marker_end=link_start + 2),
    )
    root = _chapter(
        block,
        layout=_layout(
            section,
            {block.id: (_unit(block, start=0, end=link_end, notes=notes),)},
        ),
    )
    source = _source(_units(root)[0])
    ext_link = next(
        node for node in _elements(source, "a") if node.get("href") == "https://example.com"
    )
    refs = [node for node in _elements(source, "a") if "lg-ref" in _classes(node)]
    assert [_elements(ref, "sup")[0].text for ref in refs] == ["1", "2"]
    assert ext_link.tail is None
    assert refs[0].tail is None
    assert refs[1].tail is None

    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    pattern = r"a\.lg-ref\s*\+\s*a\.lg-ref\s*\{\s*margin-left\s*:\s*0\.18em\s*;\s*\}"
    assert re.search(pattern, _STYLESHEET)
    assert re.search(pattern, web)


def test_unnumbered_note_gets_lg_note_plain_class_and_css_rules() -> None:
    """WP2: unnumbered notes get `lg-note-plain`; numbered notes do not; CSS has `.center`/`.pagebreak`/`.lg-note-plain`."""
    block = _block("‘Hello.’")
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    notes = (
        _note(None, ("Говорит Петуния.",), marker_end=None),
        _note(1, ("Привет.",), marker_end=len(block.text)),
    )
    root = _chapter(
        block,
        layout=_layout(section, {block.id: (_unit(block, notes=notes),)}),
    )
    unit = _units(root)[0]
    ol_notes = _elements(unit, "ol")
    ul_aux = _elements(unit, "ul")
    assert len(ol_notes) == 1 and "lg-notes" in _classes(ol_notes[0])
    assert len(ul_aux) == 1 and "lg-notes-aux" in _classes(ul_aux[0])
    assert ol_notes[0].getnext() is ul_aux[0]
    (numbered_item,) = _elements(ol_notes[0], "li")
    (plain_item,) = _elements(ul_aux[0], "li")
    assert "lg-note-plain" not in _classes(numbered_item)
    assert "lg-note-plain" in _classes(plain_item)

    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    assert ".lg-notes-aux > li" in _STYLESHEET
    assert ".lg-notes > li.lg-note-plain" in web
    for sheet in (_STYLESHEET, web):
        assert ".center" in sheet
        assert ".pagebreak" in sheet
        assert "p.pagebreak" in sheet


def test_long_unit_class_by_volume_and_sentence_count_and_css_rules() -> None:
    """WP7/WP1.2/WS-6: units (translated or untranslated) with visual volume > 450 get .lg-unit-long; short units do not."""
    short_block = _block("One sentence here.", block_id="b-short", order=0)
    untranslated_short = _block("Short untranslated text.", block_id="b-untr-short", order=1)
    untranslated_long = _block(
        "One. Two. Three. Four. " + "Long enough text. " * 30,
        block_id="b-untr",
        order=2,
    )
    volume_block = _block("A" * 160, block_id="b-vol", order=3)
    notes_push_block = _block("B" * 140, block_id="b-notes", order=4)
    four_sent_block = _block(
        "One short sentence. Two short ones. Three now! Four at last?",
        block_id="b-4s",
        order=5,
    )
    abbrev_three_sent = _block(
        "Mr. Dursley sat down. Mrs. Dursley stood up. Harry blinked.",
        block_id="b-3s",
        order=6,
    )
    blocks = (
        short_block,
        untranslated_short,
        untranslated_long,
        volume_block,
        notes_push_block,
        four_sent_block,
        abbrev_three_sent,
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=blocks,
    )
    root = _chapter(
        *blocks,
        layout=_layout(
            section,
            {
                short_block.id: (_unit(short_block, translation="Одно предложение."),),
                untranslated_short.id: (_unit(untranslated_short, translation=None),),
                untranslated_long.id: (_unit(untranslated_long, translation=None),),
                volume_block.id: (_unit(volume_block, translation="П" * 300),),  # 160 + 300 = 460 > 450
                notes_push_block.id: (
                    _unit(
                        notes_push_block,
                        translation="Т" * 140,
                        notes=(_note(1, ("З" * 180,), marker_end=10),),  # 140 + 140 + 180 + 40 = 500 > 450
                    ),
                ),
                four_sent_block.id: (_unit(four_sent_block, translation="Четыре предложения."),),
                abbrev_three_sent.id: (_unit(abbrev_three_sent, translation="Три предложения."),),
            },
        ),
    )
    units = _units(root)
    assert len(units) == 7
    assert "lg-unit-long" not in _classes(units[0])
    assert "lg-unit-long" not in _classes(units[1])
    assert "lg-unit-long" in _classes(units[2])
    assert "lg-unit-long" in _classes(units[3])
    assert "lg-unit-long" in _classes(units[4])
    assert "lg-unit-long" not in _classes(units[5])
    assert "lg-unit-long" not in _classes(units[6])

    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    for sheet in (_STYLESHEET, web):
        long_match = re.search(r"\.lg-unit\.lg-unit-long\s*\{([^}]+)\}", sheet)
        assert long_match is not None
        compact_long = re.sub(r"\s+", " ", long_match.group(1))
        assert "page-break-inside: auto;" in compact_long
        assert "break-inside: auto;" in compact_long
        assert re.search(r"\.lg-cover\s*\{", sheet)
        cover_img = re.search(r"\.lg-cover\s+img\s*\{([^}]+)\}", sheet)
        assert cover_img is not None
        compact_img = re.sub(r"\s+", " ", cover_img.group(1))
        assert "max-width: 100%;" in compact_img
        assert "max-height: 100%;" in compact_img


def test_cover_section_image_renders_clean_lg_cover_without_unit_chrome() -> None:
    """WP7: BlockType.IMAGE in a cover section renders inside div.lg-cover without .lg-unit or p.lg-src."""
    cover_block = DocumentBlock(
        id="b-cov",
        section_id="sec-cover",
        type=BlockType.IMAGE,
        order=0,
        text="",
        source_reference=SourceReference("cover.xhtml", "/body/img[1]"),
        attributes={"src": "cover.jpg", "alt": "Cover image", "anchor_ids": "cov-id"},
    )
    cover_section = DocumentSection(
        id="sec-cover",
        document_id="book-1",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(cover_block,),
    )
    document = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Story"),
        source_language="en",
        target_language="ru",
        sections=(cover_section,),
    )
    rendered = _render_chapters(
        EpubWriteRequest(document=document, target_path="unused.epub"),
        opaque=_OpaqueSource(None),
        warnings=_ExportWarnings(),
    )
    root = rendered[0].root
    assert _units(root) == []
    assert not any("lg-src" in _classes(node) for node in _elements(root, "p"))
    covers = [node for node in _elements(root, "div") if "lg-cover" in _classes(node)]
    assert len(covers) == 1
    assert covers[0].get("id") == "cov-id"
    imgs = _elements(covers[0], "img")
    assert len(imgs) == 1
    assert imgs[0].get("src") == "cover.jpg"
    assert imgs[0].get("alt") == "Cover image"


def test_ipa_form_standalone_ipa_class_label_and_css_rules() -> None:
    """WP1: inflected attached IPA renders `term (ipa_form /ipa/)`, standalone groups under `Произношение:` without inline markers."""
    text = "He yawned beside the colonel."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    yawn_end = text.index("yawned") + len("yawned")
    colonel_end = text.index("colonel") + len("colonel")
    notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=(),
                term="to yawn",
                ipa="/jɔːnd/",
                variant="uk",
                body=("зевать",),
                marker_end=yawn_end,
                origin="glossary_hint",
                difficulty_kinds=(),
                ipa_form="yawned",
                is_standalone_ipa=False,
            ),
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=("Произношение.",),
                term="colonel",
                ipa="/ˈkɜːnəl/",
                variant="uk",
                body=(),
                marker_end=colonel_end,
                origin="pronunciation",
                difficulty_kinds=(),
                ipa_form=None,
                is_standalone_ipa=True,
            ),
        ),
    )
    root = _chapter(block, layout=_layout(section, {block.id: (_unit(block, notes=notes),)}))
    unit = _units(root)[0]
    source = _source(unit)
    refs = [node for node in _elements(source, "a") if "lg-ref" in _classes(node)]
    assert len(refs) == 1
    assert "lg-ref-ipa" not in _classes(refs[0])
    assert _elements(refs[0], "sup")[0].text == "1"

    items = _elements(unit, "li")
    assert len(items) == 2
    assert "to yawn (yawned /jɔːnd/) (UK) — зевать" in "".join(items[0].itertext())
    ipa_forms = [el for el in _elements(items[0], "span") if "lg-ipa-form" in _classes(el)]
    assert len(ipa_forms) == 1 and ipa_forms[0].text == "yawned"
    assert {"lg-note-plain", "lg-ipa-group"} <= _classes(items[1])
    kinds = [el for el in _elements(items[1], "span") if "lg-kind" in _classes(el)]
    assert kinds == []
    ipa_items = [el for el in _elements(items[1], "span") if "lg-ipa-item" in _classes(el)]
    assert len(ipa_items) == 1
    assert [el for el in _elements(ipa_items[0], "span") if "lg-num" in _classes(el)] == []
    assert "".join(items[1].itertext()) == "colonel /ˈkɜːnəl/ (UK)"

    web = (
        Path(__file__).resolve().parents[4] / "src" / "linguary" / "web" / "static" / "linguary.css"
    ).read_text(encoding="utf-8")
    for sheet in (_STYLESHEET, web):
        assert "a.lg-ref + a.lg-ref" in sheet
        assert "a.lg-ref-ipa" not in sheet
        assert "sup.lg-ref-sep" in sheet
        assert ".lg-ipa-form" in sheet


def test_standalone_ipa_grouped_and_ordered_before_speaker() -> None:
    """Multiple standalone IPA collapse into one li.lg-ipa-group before origin='speaker'."""
    text = "The colonel queued for a draught."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=("Произношение.",),
                term="colonel",
                ipa="/ˈkɜːnəl/",
                variant="uk",
                body=(),
                marker_end=text.index("colonel") + len("colonel"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            2,
            LayoutNote(
                labels=("Произношение.",),
                term="queued",
                ipa="/kjuːd/",
                variant="uk",
                body=(),
                marker_end=text.index("queued") + len("queued"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            3,
            LayoutNote(
                labels=("Произношение.",),
                term="draught",
                ipa="/drɑːft/",
                variant="uk",
                body=(),
                marker_end=text.index("draught") + len("draught"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=(),
                term=None,
                ipa=None,
                variant=None,
                body=("Говорит Хагрид.",),
                marker_end=None,
                origin="speaker",
                difficulty_kinds=(),
            ),
        ),
    )
    features = LayoutFeatures(
        has_translation=False,
        has_notes=True,
        labels=frozenset(),
        has_ipa=True,
        has_poems=False,
        has_speakers=True,
        sections=frozenset(),
        ipa_variants=frozenset({"uk"}),
        has_standalone_ipa=True,
    )
    layout = BookLayout(
        chapters={
            section.id: ChapterLayout(
                section_id=section.id,
                number=1,
                units={block.id: (_unit(block, notes=notes),)},
                who_is_who=(),
                review=(),
            )
        },
        legend=(),
        ipa_key=(),
        who_is_who=(),
        features=features,
    )
    root = _chapter(block, layout=layout)
    unit = _units(root)[0]
    refs = [node for node in _elements(_source(unit), "a") if "lg-ref" in _classes(node)]
    assert refs == []

    items = _elements(unit, "li")
    assert len(items) == 2
    assert {"lg-note-plain", "lg-ipa-group"} <= _classes(items[0])
    assert "lg-note-plain" in _classes(items[1])
    assert "lg-ipa-group" not in _classes(items[1])
    assert "Говорит Хагрид." in "".join(items[1].itertext())

    kinds = [el for el in _elements(items[0], "span") if "lg-kind" in _classes(el)]
    assert kinds == []
    ipa_items = [el for el in _elements(items[0], "span") if "lg-ipa-item" in _classes(el)]
    assert len(ipa_items) == 3
    group_text = "".join(items[0].itertext())
    assert group_text == "colonel /ˈkɜːnəl/; queued /kjuːd/; draught /drɑːft/"
    assert "(UK)" not in group_text


def test_mixed_unit_monotonic_numbers_and_group_order() -> None:
    """Interleaved regular(1), standalone_ipa(2), regular(3), speaker keeps 1,2,3 in .lg-src and groups notes."""
    text = "He blurted colonel stuff."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=(),
                term="blurted",
                ipa=None,
                variant=None,
                body=("выпалил",),
                marker_end=text.index("blurted") + len("blurted"),
                origin="glossary_hint",
                difficulty_kinds=(),
            ),
        ),
        NumberedNote(
            2,
            LayoutNote(
                labels=("Произношение.",),
                term="colonel",
                ipa="/ˈkɜːnəl/",
                variant="uk",
                body=(),
                marker_end=text.index("colonel") + len("colonel"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            3,
            LayoutNote(
                labels=(),
                term="stuff",
                ipa=None,
                variant=None,
                body=("вещи",),
                marker_end=text.index("stuff") + len("stuff"),
                origin="glossary_hint",
                difficulty_kinds=(),
            ),
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=(),
                term=None,
                ipa=None,
                variant=None,
                body=("Говорят близнецы.",),
                marker_end=None,
                origin="speaker",
                difficulty_kinds=(),
            ),
        ),
    )
    root = _chapter(block, layout=_layout(section, {block.id: (_unit(block, notes=notes),)}))
    unit = _units(root)[0]
    refs = [node for node in _elements(_source(unit), "a") if "lg-ref" in _classes(node)]
    assert [_elements(ref, "sup")[0].text for ref in refs] == ["1", "3"]
    assert all("lg-ref-ipa" not in _classes(ref) for ref in refs)

    items = _elements(unit, "li")
    assert len(items) == 4
    assert "blurted" in "".join(items[0].itertext())
    assert "stuff" in "".join(items[1].itertext())
    assert "lg-ipa-group" in _classes(items[2])
    assert "".join(items[2].itertext()) == "colonel /ˈkɜːnəl/ (UK)"
    assert "Говорят близнецы." in "".join(items[3].itertext())
    assert refs[0].get("href") == f"#{items[0].get('id')}"
    assert refs[1].get("href") == f"#{items[1].get('id')}"


def test_show_ipa_variant_propagates_to_unit_and_both_verse_stanza_branches() -> None:
    """show_ipa_variant=False hides (UK) in render_unit, 1-line render_verse_stanza, and multi-line chunks."""
    from linguary.adapters.epub.layout_render import render_unit, render_verse_stanza
    from linguary.adapters.epub.writer import _SectionState

    line1 = _block("Colonel stood by the gate,", block_id="l1", block_type=BlockType.POEM, order=0)
    line2 = _block("Queueing long and staying late.", block_id="l2", block_type=BlockType.POEM, order=1)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(line1, line2),
    )
    u1 = _unit(
        line1,
        translation="Полковник стоял у ворот,",
        lines=True,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="colonel",
                    ipa="/ˈkɜːnəl/",
                    variant="uk",
                    body=("полковник",),
                    marker_end=len("Colonel"),
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
            ),
        ),
    )
    u2 = _unit(
        line2,
        translation="В очереди стоял долго.",
        lines=True,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=("Произношение.",),
                    term="Queueing",
                    ipa="/ˈkjuːɪŋ/",
                    variant="uk",
                    body=(),
                    marker_end=len("Queueing"),
                    origin="pronunciation",
                    difficulty_kinds=(),
                    is_standalone_ipa=True,
                ),
            ),
        ),
    )

    # 1. render_unit with show_ipa_variant=False vs True
    host_hide = etree.Element(f"{{{_XHTML}}}div")
    render_unit(
        host_hide,
        line1,
        u1,
        state=_SectionState(section=section, href="chapter.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    assert "(UK)" not in "".join(host_hide.itertext())

    host_show = etree.Element(f"{{{_XHTML}}}div")
    render_unit(
        host_show,
        line1,
        u1,
        state=_SectionState(section=section, href="chapter.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=True,
    )
    assert "(UK)" in "".join(host_show.itertext())

    # 2. render_verse_stanza len(stanza) == 1
    host_single = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host_single,
        [(line1, u1)],
        state=_SectionState(section=section, href="chapter.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    assert "(UK)" not in "".join(host_single.itertext())

    # 3. render_verse_stanza multi-line
    host_multi = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host_multi,
        [(line1, u1), (line2, u2)],
        state=_SectionState(section=section, href="chapter.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    multi_text = "".join(host_multi.itertext())
    assert "(UK)" not in multi_text
    assert "/ˈkɜːnəl/" in multi_text
    assert "/ˈkjuːɪŋ/" in multi_text


def test_language_note_with_merged_ipa_renders_form_and_pronunciation() -> None:
    """LanguageNote with term=None and merged ipa/ipa_form renders `ipa_form /ipa/ — body`."""
    text = "He went to a comprehensive school."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    note_with_form = NumberedNote(
        1,
        LayoutNote(
            labels=(),
            term=None,
            ipa="/ˌkɒmprɪˈhɛnsɪv/",
            variant="uk",
            body=("общеобразовательная школа в Британии.",),
            marker_end=text.index("comprehensive") + len("comprehensive"),
            origin="language_note",
            difficulty_kinds=(),
            ipa_form="comprehensive",
        ),
    )
    note_without_form = NumberedNote(
        2,
        LayoutNote(
            labels=(),
            term=None,
            ipa="/skuːl/",
            variant="uk",
            body=("школа.",),
            marker_end=text.index("school") + len("school"),
            origin="language_note",
            difficulty_kinds=(),
            ipa_form=None,
        ),
    )
    features = LayoutFeatures(
        has_translation=False,
        has_notes=True,
        labels=frozenset(),
        has_ipa=True,
        has_poems=False,
        has_speakers=False,
        sections=frozenset(),
        ipa_variants=frozenset({"uk"}),
    )
    layout = BookLayout(
        chapters={
            section.id: ChapterLayout(
                section_id=section.id,
                number=1,
                units={block.id: (_unit(block, notes=(note_with_form, note_without_form)),)},
                who_is_who=(),
                review=(),
            )
        },
        legend=(),
        ipa_key=(),
        who_is_who=(),
        features=features,
    )
    root = _chapter(block, layout=layout)
    items = _elements(_units(root)[0], "li")
    assert len(items) == 2
    assert (
        "".join(items[0].itertext())
        == "1 comprehensive /ˌkɒmprɪˈhɛnsɪv/ — общеобразовательная школа в Британии."
    )
    assert "".join(items[1].itertext()) == "2 /skuːl/ — школа."


def test_heading_translation_gets_lg_heading_tr_class() -> None:
    """Translated headings get `lg-tr lg-heading-tr`."""
    heading = _block(
        "The Vanishing Glass",
        block_id="h-1",
        block_type=BlockType.HEADING,
        attributes={"tag": "h2"},
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter Two",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(heading,),
    )
    root = _chapter(
        heading,
        layout=_layout(section, {heading.id: (_unit(heading, translation="Исчезнувшее стекло"),)}),
    )
    tr = next(node for node in _elements(_units(root)[0], "p") if "lg-tr" in _classes(node))
    assert _classes(tr) == {"lg-tr", "lg-heading-tr"}


def test_trim_source_spaces_and_clamp_markers_at_boundaries() -> None:
    """Trailing space before .lg-cont and leading space on .lg-cont are trimmed while clamping markers."""
    text = "First part. Second part."
    cut = text.index("Second")  # slice 0 ends with trailing space "First part. "
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    u0 = _unit(
        block,
        start=0,
        end=cut,
        translation="Первая часть.",
        ends_paragraph=False,
        notes=(_note(1, ("конец первой",), marker_end=cut),),  # marker on trailing space
    )
    u1 = _unit(
        block,
        start=cut - 1,  # starts with leading space " Second part."
        end=len(text),
        translation="Вторая часть.",
        continues=True,
        ends_paragraph=True,
        notes=(_note(1, ("начало второй",), marker_end=cut),),  # marker on trimmed leading space
    )
    root = _chapter(block, layout=_layout(section, {block.id: (u0, u1)}))
    units = _units(root)
    assert _plain(_source(units[0])) == "First part."
    assert _plain(_source(units[1])) == "Second part."
    refs0 = [n for n in _elements(_source(units[0]), "a") if "lg-ref" in _classes(n)]
    refs1 = [n for n in _elements(_source(units[1]), "a") if "lg-ref" in _classes(n)]
    assert len(refs0) == 1
    assert _text_before(_source(units[0]), refs0[0]) == "First part."
    assert len(refs1) == 1
    assert _text_before(_source(units[1]), refs1[0]) == ""


def test_stylesheet_e_ink_rules_order_and_cleanups() -> None:
    """EPUB _STYLESHEET satisfies all e-ink rules, ordering invariants, and removes opacity/.lg-method."""
    assert ".lg-method" not in _STYLESHEET
    assert "img {" in _STYLESHEET or re.search(r"(?:^|\n)img\s*\{", _STYLESHEET)
    img_match = re.search(r"(?:^|\n)img\s*\{([^}]+)\}", _STYLESHEET)
    assert img_match is not None
    assert "max-width: 100%;" in img_match.group(1)
    assert "height: auto;" in img_match.group(1)

    ipa_match = re.search(r"(?:^|\n)\.lg-ipa\s*\{([^}]+)\}", _STYLESHEET)
    assert ipa_match is not None
    assert "Charis SIL" in ipa_match.group(1)
    assert "hyphens: none;" in ipa_match.group(1)

    # -webkit-hyphens and -epub-hyphens inside the main .lg-tr block
    tr_match = re.search(r"(?:^|\n)\.lg-tr\s*\{([^}]+)\}", _STYLESHEET)
    assert tr_match is not None
    assert "-webkit-hyphens: auto;" in tr_match.group(1)
    assert "-epub-hyphens: auto;" in tr_match.group(1)

    # .lg-tr.lg-heading-tr and .center .lg-tr, .center .lg-notes / .center .lg-notes-aux strictly AFTER .lg-tr { ... }
    heading_tr_match = re.search(r"\.lg-tr\.lg-heading-tr\s*\{([^}]+)\}", _STYLESHEET)
    center_tr_match = re.search(r"\.center\s+\.lg-tr,\s*\.center\s+\.lg-notes\s*\{([^}]+)\}", _STYLESHEET)
    center_aux_match = re.search(r"\.center\s+\.lg-notes-aux\s*\{([^}]+)\}", _STYLESHEET)
    assert heading_tr_match is not None and heading_tr_match.start() > tr_match.end()
    assert center_tr_match is not None and center_tr_match.start() > tr_match.end()
    assert "text-align: left;" in center_tr_match.group(1)
    assert center_aux_match is not None and center_aux_match.start() > tr_match.end()
    assert "text-align: left;" in center_aux_match.group(1)

    # Compact editorial .linguary-previously
    prev_match = re.search(r"(?:^|\n)\.linguary-previously\s*\{([^}]+)\}", _STYLESHEET)
    assert prev_match is not None
    prev_body = prev_match.group(1)
    assert "font-size: 0.86em;" in prev_body
    assert "border-top: 0.06em solid;" in prev_body
    assert "border-bottom: 0.06em solid;" in prev_body
    assert "border-left: none;" in prev_body
    assert "color: inherit;" in prev_body

    # .lg-notes-aux > li.lg-ipa-group margin-top and .lg-note-part replaces .lg-notes p
    assert ".lg-notes p" not in _STYLESHEET
    assert re.search(r"\.lg-note-part\s*\{\s*display\s*:\s*inline\s*;\s*\}", _STYLESHEET)
    ipa_group_match = re.search(r"\.lg-notes-aux\s*>\s*li\.lg-ipa-group\s*\{([^}]+)\}", _STYLESHEET)
    assert ipa_group_match is not None
    assert "margin-top: 0.25em;" in ipa_group_match.group(1)

    # a.lg-ref sup, .lg-num sets upright regular-weight superscripts for screen and print
    ref_sup_match = re.search(
        r"a\.lg-ref\s+sup,\s*\.lg-num\s*\{([^}]+)\}", _STYLESHEET
    )
    assert ref_sup_match is not None
    assert "font-style: normal;" in ref_sup_match.group(1)
    assert "font-weight: normal;" in ref_sup_match.group(1)

    sep_match = re.search(r"sup\.lg-ref-sep\s*\{([^}]+)\}", _STYLESHEET)
    assert sep_match is not None
    assert "font-style: normal;" in sep_match.group(1)
    assert "font-weight: normal;" in sep_match.group(1)

    # Obsolete screen-only / letter-IPA CSS rules are removed
    assert "a.lg-ref-ipa" not in _STYLESHEET
    assert "a.lg-backref" not in _STYLESHEET
    assert ".lg-ipa-key-link" not in _STYLESHEET
    assert ".lg-example-ref-ipa" not in _STYLESHEET

    assert "a.lg-ref:link" in _STYLESHEET
    assert ".lg-unit.lg-end.lg-unit-compact" in _STYLESHEET
    assert ".lg-frontmatter-centered" in _STYLESHEET
    assert ".lg-url" in _STYLESHEET
    assert ".lg-license" in _STYLESHEET


def test_update_quote_state_preserves_open_quote_across_british_word_final_apostrophe() -> None:
    """Word-final British apostrophes (`Dursleys’ `, `rabbitin’ `) do not close an open single quote."""
    from linguary.adapters.epub.layout_render import _update_quote_state

    state = {
        "double_curly": 0,
        "single_curly": 0,
        "guillemet": 0,
        "double_straight": 0,
        "single_straight": 0,
    }
    _update_quote_state("‘He visited the Dursleys’ house,", state)
    assert state["single_curly"] == 1
    _update_quote_state("And kept rabbitin’ on all night.’", state)
    assert state["single_curly"] == 0


def test_render_unit_trims_newlines_only_for_prose_and_split_leading_headings_skips_empty_other() -> None:
    """`render_unit` trims `\\r\\n` on prose (`not unit.lines`), preserves `\\n` on poems; `_split_leading_headings` skips empty non-opaque OTHER."""
    from linguary.adapters.epub.writer import _split_leading_headings
    from linguary.domain import SupportStatus

    prose = _block("First part.\r\n\nSecond part.\r\n", block_id="b-prose")
    cut = prose.text.index("Second")
    u0 = _unit(prose, start=0, end=cut, ends_paragraph=False, lines=False)
    u1 = _unit(prose, start=cut - 2, end=len(prose.text), continues=True, ends_paragraph=True, lines=False)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(prose,),
    )
    root = _chapter(prose, layout=_layout(section, {prose.id: (u0, u1)}))
    rendered_units = _units(root)
    assert _plain(_source(rendered_units[0])) == "First part."
    assert _plain(_source(rendered_units[1])) == "Second part."

    # Poem unit (`lines=True`) keeps `\n` inside/around boundaries when not `" \t"`.
    poem = _block("Line one\n", block_id="b-poem", block_type=BlockType.POEM)
    poem_sec = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Poem",
        order=0,
        source_resource_path="poem.xhtml",
        blocks=(poem,),
    )
    poem_root = _chapter(
        poem,
        layout=_layout(poem_sec, {poem.id: (_unit(poem, lines=True),)}),
    )
    assert _elements(_source(_units(poem_root)[0]), "br") != []

    # `_split_leading_headings`: empty non-opaque OTHER before heading is kept in leading prefix;
    # PRESERVE_OPAQUE OTHER or non-empty OTHER stops scanning.
    empty_anchor = DocumentBlock(
        id="other-anchor",
        section_id="sec-1",
        type=BlockType.OTHER,
        order=0,
        text="",
        source_reference=SourceReference("ch1.xhtml", "/body/span[1]"),
        support_status=SupportStatus.SUPPORTED,
    )
    heading = _block("Chapter One", block_id="h1", block_type=BlockType.HEADING, order=1)
    trailing_empty = DocumentBlock(
        id="other-trail",
        section_id="sec-1",
        type=BlockType.OTHER,
        order=2,
        text="   ",
        source_reference=SourceReference("ch1.xhtml", "/body/span[2]"),
        support_status=SupportStatus.SUPPORTED,
    )
    para = _block("Body text.", block_id="p1", order=3)
    leading, body = _split_leading_headings((empty_anchor, heading, trailing_empty, para))
    assert leading == (empty_anchor, heading)
    assert body == (trailing_empty, para)

    opaque_other = DocumentBlock(
        id="other-hr",
        section_id="sec-1",
        type=BlockType.OTHER,
        order=0,
        text="",
        source_reference=SourceReference("ch1.xhtml", "/body/hr[1]"),
        support_status=SupportStatus.PRESERVE_OPAQUE,
    )
    assert _split_leading_headings((opaque_other, heading, para)) == ((), (opaque_other, heading, para))


def test_body_language_and_xml_lang_on_notes_source_and_translation() -> None:
    """English note bodies get `lang="en" xml:lang="en"`, while `.lg-src`, `.lg-tr`, and `ol.lg-notes` all carry `lang` + `xml:lang`."""
    from linguary.adapters.epub.layout_render import render_verse_stanza
    from linguary.adapters.epub.writer import _SectionState, _XML_LANG

    text = "She looked up with a faint smile and grinned."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=("Игра слов.",),
                term=None,
                ipa=None,
                variant=None,
                body=("weak, soft, hard to see",),
                marker_end=text.index("faint") + len("faint"),
                origin="assistance",
                difficulty_kinds=("wordplay",),
                body_language="en",
            ),
            marker_label="1",
        ),
        NumberedNote(
            2,
            LayoutNote(
                labels=(),
                term="grinned",
                ipa=None,
                variant=None,
                body=("ухмыльнулась",),
                marker_end=text.index("grinned") + len("grinned"),
                origin="glossary_hint",
                difficulty_kinds=(),
                body_language="ru",
            ),
            marker_label="2",
        ),
    )
    root = _chapter(
        block,
        layout=_layout(
            section,
            {block.id: (_unit(block, translation="Она подняла взгляд.", notes=notes),)},
        ),
    )
    unit = _units(root)[0]
    src = _source(unit)
    assert src.get("lang") == "en"
    assert src.get(_XML_LANG) == "en"
    tr = next(el for el in _elements(unit, "p") if "lg-tr" in _classes(el))
    assert tr.get("lang") == "ru"
    assert tr.get(_XML_LANG) == "ru"

    ol = _elements(unit, "ol")[0]
    assert ol.get("lang") == "ru"
    assert ol.get(_XML_LANG) == "ru"

    items = _elements(ol, "li")
    assert len(items) == 2
    kind_span = next(el for el in _elements(items[0], "span") if "lg-kind" in _classes(el))
    assert kind_span.text == "Игра слов."
    assert kind_span.get("lang") is None
    en_body = next(
        el for el in _elements(items[0], "span") if "lg-note-body" in _classes(el)
    )
    assert en_body.get("lang") == "en"
    assert en_body.get(_XML_LANG) == "en"

    ru_body = next(
        el for el in _elements(items[1], "span") if "lg-note-body" in _classes(el)
    )
    assert ru_body.get("lang") is None
    assert ru_body.get(_XML_LANG) is None

    # Verse stanza branch also sets both `lang` and `xml:lang` on `.lg-src`, `.lg-tr`, and `ol.lg-notes`.
    l1 = _block("Line one", block_id="v1", block_type=BlockType.POEM, order=0)
    l2 = _block("Line two", block_id="v2", block_type=BlockType.POEM, order=1)
    v_sec = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Verse",
        order=1,
        source_resource_path="verse.xhtml",
        blocks=(l1, l2),
    )
    host = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host,
        [
            (l1, _unit(l1, translation="Строка один", lines=True)),
            (l2, _unit(l2, translation="Строка два", lines=True)),
        ],
        state=_SectionState(section=v_sec, href="verse.xhtml", number=1),
        source_language="en",
        target_language="ru",
    )
    v_src = next(el for el in _elements(host, "p") if "lg-src" in _classes(el))
    v_tr = next(el for el in _elements(host, "p") if "lg-tr" in _classes(el))
    assert v_src.get("lang") == "en" and v_src.get(_XML_LANG) == "en"
    assert v_tr.get("lang") == "ru" and v_tr.get(_XML_LANG) == "ru"


def test_standalone_ipa_renders_without_inline_markers_while_regular_notes_stay_sequential() -> None:
    """Standalone IPA renders cleanly under `Произношение:` with no inline marker, while regular notes stay `1, 2, 3`."""
    text = "He expected mysterious nonsense today."
    block = _block(text)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(block,),
    )
    notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=(),
                term="expected",
                ipa=None,
                variant=None,
                body=("ожидал",),
                marker_end=text.index("expected") + len("expected"),
                origin="glossary_hint",
                difficulty_kinds=(),
            ),
            marker_label="1",
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=("Произношение.",),
                term="mysterious",
                ipa="/mɪˈstɪərɪəs/",
                variant="uk",
                body=(),
                marker_end=text.index("mysterious") + len("mysterious"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            2,
            LayoutNote(
                labels=(),
                term="nonsense",
                ipa=None,
                variant=None,
                body=("чепуха",),
                marker_end=text.index("nonsense") + len("nonsense"),
                origin="glossary_hint",
                difficulty_kinds=(),
            ),
            marker_label="2",
        ),
        NumberedNote(
            3,
            LayoutNote(
                labels=(),
                term="today",
                ipa=None,
                variant=None,
                body=("сегодня",),
                marker_end=text.index("today") + len("today"),
                origin="glossary_hint",
                difficulty_kinds=(),
            ),
            marker_label="3",
        ),
    )
    root = _chapter(block, layout=_layout(section, {block.id: (_unit(block, notes=notes),)}))
    unit = _units(root)[0]
    refs = [node for node in _elements(_source(unit), "a") if "lg-ref" in _classes(node)]
    assert [_elements(ref, "sup")[0].text for ref in refs] == ["1", "2", "3"]
    assert all("lg-ref-ipa" not in _classes(ref) for ref in refs)

    items = _elements(unit, "li")
    assert len(items) == 4
    assert [
        _elements(items[i], "span")[0].text for i in (0, 1, 2)
    ] == ["1", "2", "3"]
    ipa_group = items[3]
    assert "lg-ipa-group" in _classes(ipa_group)
    ipa_item = next(el for el in _elements(ipa_group, "span") if "lg-ipa-item" in _classes(el))
    assert [el for el in _elements(ipa_item, "span") if "lg-num" in _classes(el)] == []
    assert "".join(ipa_group.itertext()) == "mysterious /mɪˈstɪərɪəs/ (UK)"


@pytest.mark.parametrize("block_type", [BlockType.POEM, BlockType.QUOTE])
def test_render_verse_stanza_renumbers_regular_notes_and_keeps_ipa_unmarked(
    block_type: BlockType,
) -> None:
    """2-line verse chunk with regular + standalone IPA renumbers regular `1, 2` and groups IPA cleanly without markers."""
    from linguary.adapters.epub.layout_render import render_verse_stanza
    from linguary.adapters.epub.writer import _SectionState

    line1 = _block("Colonel stood by the gate,", block_id="l1", block_type=block_type, order=0)
    line2 = _block("Queueing long and staying late.", block_id="l2", block_type=block_type, order=1)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Verse",
        order=0,
        source_resource_path="verse.xhtml",
        blocks=(line1, line2),
    )
    u1 = _unit(
        line1,
        translation="Полковник стоял у ворот,",
        lines=True,
        notes=(
            NumberedNote(
                None,
                LayoutNote(
                    labels=("Произношение.",),
                    term="Colonel",
                    ipa="/ˈkɜːnəl/",
                    variant="uk",
                    body=(),
                    marker_end=len("Colonel"),
                    origin="pronunciation",
                    difficulty_kinds=(),
                    is_standalone_ipa=True,
                ),
            ),
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="gate",
                    ipa=None,
                    variant=None,
                    body=("ворота",),
                    marker_end=line1.text.index("gate") + len("gate"),
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
                marker_label="1",
            ),
        ),
    )
    u2 = _unit(
        line2,
        translation="В очереди стоял долго.",
        lines=True,
        notes=(
            NumberedNote(
                None,
                LayoutNote(
                    labels=("Произношение.",),
                    term="Queueing",
                    ipa="/ˈkjuːɪŋ/",
                    variant="uk",
                    body=(),
                    marker_end=len("Queueing"),
                    origin="pronunciation",
                    difficulty_kinds=(),
                    is_standalone_ipa=True,
                ),
            ),
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="late",
                    ipa=None,
                    variant=None,
                    body=("поздно",),
                    marker_end=line2.text.index("late") + len("late"),
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
                marker_label="1",
            ),
        ),
    )
    host = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host,
        [(line1, u1), (line2, u2)],
        state=_SectionState(section=section, href="verse.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    classes = _classes(host[0])
    assert {"lg-unit", "lg-poem", "lg-poem-stanza"} <= classes
    assert ("lg-quote" in classes) is (block_type is BlockType.QUOTE)
    assert len(_elements(host, "br")) == 2
    src = next(el for el in _elements(host, "p") if "lg-src" in _classes(el))
    refs = [el for el in _elements(src, "a") if "lg-ref" in _classes(el)]
    assert [_elements(ref, "sup")[0].text for ref in refs] == ["1", "2"]
    assert all("lg-ref-ipa" not in _classes(ref) for ref in refs)

    items = _elements(host, "li")
    assert len(items) == 3
    regular_nums = [
        next(el for el in _elements(li, "span") if "lg-num" in _classes(el)).text
        for li in items[:2]
    ]
    assert regular_nums == ["1", "2"]
    assert "lg-ipa-group" in _classes(items[2])
    ipa_items = [el for el in _elements(items[2], "span") if "lg-ipa-item" in _classes(el)]
    assert len(ipa_items) == 2
    assert all(
        [el for el in _elements(el, "span") if "lg-num" in _classes(el)] == []
        for el in ipa_items
    )
    assert "".join(items[2].itertext()) == "Colonel /ˈkɜːnəl/; Queueing /ˈkjuːɪŋ/"
    assert refs[0].get("href") == f"#{items[0].get('id')}"
    assert refs[1].get("href") == f"#{items[1].get('id')}"


def test_render_unit_emits_data_block_id_including_continuations_and_headings() -> None:
    """Regular units, headings, `lg-cont` continuations, and 1-line verse all carry `data-block-id`."""
    from linguary.adapters.epub.layout_render import render_verse_stanza
    from linguary.adapters.epub.writer import _SectionState

    heading = _block(
        "Chapter One",
        block_id="blk-heading",
        block_type=BlockType.HEADING,
        order=0,
        attributes={"tag": "h1"},
    )
    split_text = "First part of a long paragraph. Second part of the same paragraph."
    split_block = _block(split_text, block_id="blk-split", order=1)
    cut = split_text.index(" Second")
    plain_block = _block("Short standalone paragraph.", block_id="blk-plain", order=2)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(heading, split_block, plain_block),
    )
    root = _chapter(
        heading,
        split_block,
        plain_block,
        layout=_layout(
            section,
            {
                heading.id: (_unit(heading, translation="Глава первая"),),
                split_block.id: (
                    _unit(split_block, end=cut, translation="Первая часть.", ends_paragraph=False),
                    _unit(
                        split_block,
                        start=cut,
                        translation="Вторая часть.",
                        continues=True,
                        ends_paragraph=True,
                    ),
                ),
                plain_block.id: (_unit(plain_block, translation="Короткий абзац."),),
            },
        ),
    )

    units = _units(root)
    assert [u.get("data-block-id") for u in units] == [
        "blk-heading",
        "blk-split",
        "blk-split",
        "blk-plain",
    ]
    assert "lg-cont" in _classes(units[2])
    assert all(u.get("data-block-ids") is None for u in units)

    single_verse = _block("A single verse line.", block_id="blk-verse-1", block_type=BlockType.POEM, order=0)
    host = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host,
        [(single_verse, _unit(single_verse, translation="Одна строка стиха.", lines=True))],
        state=_SectionState(section=section, href="chapter.xhtml", number=1),
        source_language="en",
        target_language="ru",
    )
    verse_units = _units(host)
    assert len(verse_units) == 1
    assert verse_units[0].get("data-block-id") == "blk-verse-1"
    assert verse_units[0].get("data-block-ids") is None


def test_render_verse_stanza_emits_per_chunk_data_block_ids_and_single_chunk_id() -> None:
    """Multi-chunk verse stanzas emit only each chunk's block IDs; 1-block chunks use `data-block-id`."""
    from linguary.adapters.epub.layout_render import render_verse_stanza
    from linguary.adapters.epub.writer import _SectionState

    lines = [
        _block(
            f"Verse line number {idx}, ending cleanly." if idx % 4 == 0 else f"Verse line number {idx},",
            block_id=f"verse-{idx}",
            block_type=BlockType.POEM,
            order=idx - 1,
            section_id="sec-verse",
        )
        for idx in range(1, 13)
    ]
    section = DocumentSection(
        id="sec-verse",
        document_id="book-1",
        title="Song",
        order=0,
        source_resource_path="song.xhtml",
        blocks=tuple(lines),
    )
    stanza = [(line, _unit(line, translation=f"Строка {idx}.", lines=True)) for idx, line in enumerate(lines, 1)]
    host = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host,
        stanza,
        state=_SectionState(section=section, href="song.xhtml", number=1),
        source_language="en",
        target_language="ru",
    )
    chunks = _units(host)
    assert len(chunks) >= 2
    assert "lg-cont" not in _classes(chunks[0])
    assert all("lg-cont" in _classes(chunk) for chunk in chunks[1:])

    all_ids = [line.id for line in lines]
    emitted_by_chunk: list[list[str]] = []
    for chunk in chunks:
        assert chunk.get("data-block-id") is None
        raw_ids = chunk.get("data-block-ids")
        assert raw_ids is not None
        ids = raw_ids.split()
        assert len(ids) > 1
        assert ids != all_ids, "chunk must carry only its own block IDs, not the whole stanza"
        emitted_by_chunk.append(ids)

    flattened = [bid for ids in emitted_by_chunk for bid in ids]
    assert flattened == all_ids
    assert len(set(flattened)) == len(all_ids)

    # Single-block chunk inside multi-entry stanza loop uses `data-block-id`, not `data-block-ids`.
    repeated_block = _block("First half\nSecond half", block_id="verse-single-chunk", block_type=BlockType.POEM, order=0)
    single_host = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        single_host,
        [
            (repeated_block, _unit(repeated_block, start=0, end=10, lines=True)),
            (repeated_block, _unit(repeated_block, start=11, end=len(repeated_block.text), lines=True)),
        ],
        state=_SectionState(section=section, href="song.xhtml", number=1),
        source_language="en",
        target_language="ru",
    )
    single_chunks = _units(single_host)
    assert len(single_chunks) == 1
    assert single_chunks[0].get("data-block-id") == "verse-single-chunk"
    assert single_chunks[0].get("data-block-ids") is None


def test_legend_synthetic_examples_omit_data_block_id() -> None:
    """Synthetic legend mini-examples in `book_pages.py` must not carry `data-block-id` attributes."""
    from linguary.adapters.epub.book_pages import legend_document

    for english_help, has_translation in ((False, True), (True, False)):
        root = legend_document(
            ("Инструкция для читателя.",),
            language="ru",
            stylesheet="style.css",
            source_language="en",
            include_example=True,
            english_help=english_help,
            has_translation=has_translation,
            has_standalone_ipa=True,
            has_speakers=True,
        )
        legend_units = _units(root)
        assert legend_units
        for unit in legend_units:
            assert unit.get("data-block-id") is None
            assert unit.get("data-block-ids") is None


def test_mr_h1_multipart_note_uses_span_parts_with_lang_and_separates_ol_from_ul_aux() -> None:
    """MR H1: multi-part notes render `<span class='lg-note-part'>` with `lang`/`xml:lang`; `ol.lg-notes` holds only numbered footnotes and `ul.lg-notes-aux` holds unnumbered, IPA, and speaker rows."""
    from linguary.adapters.epub.layout_render import render_verse_stanza
    from linguary.adapters.epub.writer import _SectionState, _XML_LANG

    text = "She gave a faint, mysterious smile."
    b_mixed = _block(text, block_id="b-mixed", order=0)
    b_numbered_only = _block("A short note.", block_id="b-num", order=1)
    b_aux_only = _block("‘Are you ready?’", block_id="b-aux", order=2)
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter One",
        order=0,
        source_resource_path="chapter.xhtml",
        blocks=(b_mixed, b_numbered_only, b_aux_only),
    )
    mixed_notes = (
        NumberedNote(
            1,
            LayoutNote(
                labels=(),
                term="faint",
                ipa=None,
                variant=None,
                body=("weak, soft", "hard to see"),
                marker_end=text.index("faint") + len("faint"),
                origin="glossary_hint",
                difficulty_kinds=(),
                body_language="en",
            ),
            marker_label="1",
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=(),
                term=None,
                ipa=None,
                variant=None,
                body=("Общее пояснение.", "Дополнение."),
                marker_end=None,
                origin="assistance",
                difficulty_kinds=(),
            ),
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=("Произношение.",),
                term="mysterious",
                ipa="/mɪˈstɪərɪəs/",
                variant="uk",
                body=(),
                marker_end=text.index("mysterious") + len("mysterious"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=(),
                term=None,
                ipa=None,
                variant=None,
                body=("Говорит Анна",),
                marker_end=None,
                origin="speaker",
                difficulty_kinds=(),
            ),
        ),
    )
    root = _chapter(
        b_mixed,
        b_numbered_only,
        b_aux_only,
        layout=_layout(
            section,
            {
                b_mixed.id: (_unit(b_mixed, notes=mixed_notes),),
                b_numbered_only.id: (
                    _unit(
                        b_numbered_only,
                        notes=(_note(1, ("короткая заметка",), marker_end=len("A short")),),
                    ),
                ),
                b_aux_only.id: (
                    _unit(
                        b_aux_only,
                        notes=(
                            NumberedNote(
                                None,
                                LayoutNote(
                                    labels=(),
                                    term=None,
                                    ipa=None,
                                    variant=None,
                                    body=("Говорит Анна",),
                                    marker_end=None,
                                    origin="speaker",
                                    difficulty_kinds=(),
                                ),
                            ),
                        ),
                    ),
                ),
            },
        ),
    )

    mixed_unit, num_unit, aux_unit = _units(root)

    # 1. Mixed unit: ol.lg-notes followed immediately by ul.lg-notes-aux, zero <p> inside any <li>.
    mixed_ol = _elements(mixed_unit, "ol")
    mixed_ul = _elements(mixed_unit, "ul")
    assert len(mixed_ol) == 1 and "lg-notes" in _classes(mixed_ol[0])
    assert len(mixed_ul) == 1 and "lg-notes-aux" in _classes(mixed_ul[0])
    assert mixed_ol[0].getnext() is mixed_ul[0]
    assert mixed_ul[0].get("lang") == "ru" and mixed_ul[0].get(_XML_LANG) == "ru"

    (ol_li,) = _elements(mixed_ol[0], "li")
    assert _elements(ol_li, "p") == []
    ol_parts = [el for el in _elements(ol_li, "span") if "lg-note-part" in _classes(el)]
    assert [el.text for el in ol_parts] == ["weak, soft", "hard to see"]
    assert ol_parts[0].tail == " — "
    assert ol_parts[1].tail is None
    for part in ol_parts:
        assert part.get("lang") == "en"
        assert part.get(_XML_LANG) == "en"

    aux_lis = _elements(mixed_ul[0], "li")
    assert len(aux_lis) == 3
    for li in aux_lis:
        assert _elements(li, "p") == []
        assert "lg-note-plain" in _classes(li)
        assert [el for el in _elements(li, "span") if "lg-num" in _classes(el)] == []
    unnum_parts = [el for el in _elements(aux_lis[0], "span") if "lg-note-part" in _classes(el)]
    assert [el.text for el in unnum_parts] == ["Общее пояснение.", "Дополнение."]
    assert unnum_parts[0].tail == " — "
    assert unnum_parts[0].get("lang") is None
    assert "lg-ipa-group" in _classes(aux_lis[1])
    assert "".join(aux_lis[1].itertext()) == "mysterious /mɪˈstɪərɪəs/ (UK)"
    assert "lg-ipa-group" not in _classes(aux_lis[2])
    assert "".join(aux_lis[2].itertext()) == "Говорит Анна"

    # 2. Numbered-only unit emits only ol.lg-notes.
    assert len(_elements(num_unit, "ol")) == 1
    assert _elements(num_unit, "ul") == []

    # 3. Aux-only unit emits only ul.lg-notes-aux (no empty ol.lg-notes).
    assert _elements(aux_unit, "ol") == []
    assert len(_elements(aux_unit, "ul")) == 1
    assert "lg-notes-aux" in _classes(_elements(aux_unit, "ul")[0])

    # 4. Multi-line verse stanza splits numbered notes and standalone IPA/speakers identically.
    v1 = _block("Colonel stood by the gate,", block_id="v1", block_type=BlockType.POEM, order=0)
    v2 = _block("Wait until it gets too late.", block_id="v2", block_type=BlockType.POEM, order=1)
    v_sec = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Verse",
        order=0,
        source_resource_path="verse.xhtml",
        blocks=(v1, v2),
    )
    host = etree.Element(f"{{{_XHTML}}}div")
    render_verse_stanza(
        host,
        [
            (
                v1,
                _unit(
                    v1,
                    lines=True,
                    notes=(
                        NumberedNote(
                            1,
                            LayoutNote(
                                labels=(),
                                term="gate",
                                ipa=None,
                                variant=None,
                                body=("ворота", "калитка"),
                                marker_end=v1.text.index("gate") + len("gate"),
                                origin="glossary_hint",
                                difficulty_kinds=(),
                            ),
                            marker_label="1",
                        ),
                        NumberedNote(
                            None,
                            LayoutNote(
                                labels=(),
                                term="Colonel",
                                ipa="/ˈkɜːnəl/",
                                variant="uk",
                                body=(),
                                marker_end=len("Colonel"),
                                origin="pronunciation",
                                difficulty_kinds=(),
                                is_standalone_ipa=True,
                            ),
                        ),
                    ),
                ),
            ),
            (
                v2,
                _unit(
                    v2,
                    lines=True,
                    notes=(
                        NumberedNote(
                            None,
                            LayoutNote(
                                labels=(),
                                term=None,
                                ipa=None,
                                variant=None,
                                body=("Говорит стражник",),
                                marker_end=None,
                                origin="speaker",
                                difficulty_kinds=(),
                            ),
                        ),
                    ),
                ),
            ),
        ],
        state=_SectionState(section=v_sec, href="verse.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    v_ol = _elements(host, "ol")
    v_ul = _elements(host, "ul")
    assert len(v_ol) == 1 and "lg-notes" in _classes(v_ol[0])
    assert len(v_ul) == 1 and "lg-notes-aux" in _classes(v_ul[0])
    assert v_ol[0].getnext() is v_ul[0]
    assert [p for li in _elements(host, "li") for p in _elements(li, "p")] == []
    assert len(_elements(v_ol[0], "li")) == 1
    assert len(_elements(v_ul[0], "li")) == 2


def test_standalone_ipa_renders_gloss_with_and_without_variant_and_omits_dash_when_empty() -> None:
    """MR Q4: standalone IPA renders ` — <span class="lg-ipa-gloss">` only when `body` is non-empty."""
    from linguary.adapters.epub.layout_render import _SectionState, render_unit

    text = "A mysterious colonel arrived."
    block = _block(text, block_id="b-gloss")
    notes = (
        NumberedNote(
            None,
            LayoutNote(
                labels=(),
                term="mysterious",
                ipa="/mɪˈstɪəriəs/",
                variant="uk",
                body=("таинственный",),
                marker_end=text.index("mysterious") + len("mysterious"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
        NumberedNote(
            None,
            LayoutNote(
                labels=(),
                term="colonel",
                ipa="/ˈkɜːnəl/",
                variant="uk",
                body=(),
                marker_end=text.index("colonel") + len("colonel"),
                origin="pronunciation",
                difficulty_kinds=(),
                is_standalone_ipa=True,
            ),
        ),
    )

    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(block,),
    )
    unit = _unit(block, translation="Прибыл таинственный полковник.", notes=notes)

    single_root = etree.Element(f"{{{_XHTML}}}div")
    render_unit(
        single_root,
        block,
        unit,
        state=_SectionState(section=section, href="ch1.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    group_li = next(li for li in _elements(single_root, "li") if "lg-ipa-group" in _classes(li))
    assert "".join(group_li.itertext()) == "mysterious /mɪˈstɪəriəs/ — таинственный; colonel /ˈkɜːnəl/"
    ipa_items = [el for el in _elements(group_li, "span") if "lg-ipa-item" in _classes(el)]
    assert len(ipa_items) == 2
    gloss_first = [el for el in _elements(ipa_items[0], "span") if "lg-ipa-gloss" in _classes(el)]
    assert ["".join(el.itertext()) for el in gloss_first] == ["таинственный"]
    assert [el for el in _elements(ipa_items[1], "span") if "lg-ipa-gloss" in _classes(el)] == []
    assert "—" not in "".join(ipa_items[1].itertext())

    mixed_root = etree.Element(f"{{{_XHTML}}}div")
    render_unit(
        mixed_root,
        block,
        unit,
        state=_SectionState(section=section, href="ch1.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=True,
    )
    mixed_li = next(li for li in _elements(mixed_root, "li") if "lg-ipa-group" in _classes(li))
    assert "".join(mixed_li.itertext()) == "mysterious /mɪˈstɪəriəs/ (UK) — таинственный; colonel /ˈkɜːnəl/ (UK)"





