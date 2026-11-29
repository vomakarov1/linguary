"""Integration tests for WP2: backmatter export, A2 v4 validation, nav.xhtml dedup, IPA skip and empty_decoration aggregation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import pytest
from epub_builder import build_epub, xhtml_document
from lxml import etree

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.adapters.epub import EbookLibEpubReader, EpubExportWriter
from linguary.adapters.epub.writer import _Chapter, _navigation
from linguary.adapters.llm import FakeReply
from linguary.application.layout.book import LayoutInputs, build_book_layout
from linguary.application.ports.epub import EpubReadRequest, EpubWriteRequest
from linguary.application.ports.persistence import BookRecord
from linguary.application.use_cases.approve_glossary import StartProcessingCommand
from linguary.application.use_cases.export_book import _ensure_content_plans
from linguary.application.use_cases.reset_processing import ChooseBookConditions
from linguary.composition import build_application, drain_tasks
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    ImportWarningKind,
    LearningMaterial,
    SourceReference,
    TaskStatus,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.domain.content_plan import ContentEvidence, ContentPlan
from linguary.domain.document import SectionRole
from tests.correction_fakes import CorrectionAwareFakeLLMClient as FakeLLMClient

_XHTML_NS = "http://www.w3.org/1999/xhtml"
_EPUB_NS = "http://www.idpf.org/2007/ops"
_NS = {"x": _XHTML_NS, "epub": _EPUB_NS}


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


def _plan(section_id: str, *pairs: tuple[str, BlockTreatment]) -> TreatmentPlan:
    return TreatmentPlan(
        section_id=section_id,
        items=tuple(TreatmentPlanItem(block_id=block_id, treatment=treatment) for block_id, treatment in pairs),
    )


def _build_hp_like_document() -> CanonicalDocument:
    cover = DocumentSection(
        id="sec-cover",
        document_id="book-hp",
        title="Cover",
        order=0,
        source_resource_path="cover.xhtml",
        blocks=(
            _block("sec-cover", "b-cover", "", BlockType.IMAGE, 0, resource_path="cover.xhtml", attributes={"src": "cover.jpg"}),
        ),
    )
    copy_front = DocumentSection(
        id="sec-copy",
        document_id="book-hp",
        title="Copyright",
        order=1,
        source_resource_path="copyright.xhtml",
        blocks=(
            _block("sec-copy", "b-copy-h", "Copyright", BlockType.HEADING, 0, resource_path="copyright.xhtml"),
            _block("sec-copy", "b-copy-p", "Copyright © J.K. Rowling 1997. All rights reserved.", BlockType.PARAGRAPH, 1, resource_path="copyright.xhtml"),
        ),
    )
    ch1 = DocumentSection(
        id="sec-ch1",
        document_id="book-hp",
        title="Chapter One",
        order=2,
        source_resource_path="ch01.xhtml",
        blocks=(
            _block("sec-ch1", "b-ch1-h", "Chapter One", BlockType.HEADING, 0, resource_path="ch01.xhtml"),
            _block("sec-ch1", "b-ch1-p", "Mr and Mrs Dursley were proud to say that they were normal.", BlockType.PARAGRAPH, 1, resource_path="ch01.xhtml"),
        ),
    )
    also_by = DocumentSection(
        id="sec-also-by",
        document_id="book-hp",
        title="Also By J.K. Rowling",
        order=3,
        source_resource_path="also_by.xhtml",
        blocks=(
            _block("sec-also-by", "b-ab-h", "Also By J.K. Rowling", BlockType.HEADING, 0, resource_path="also_by.xhtml"),
            _block("sec-also-by", "b-ab-p", "Harry Potter and the Chamber of Secrets.", BlockType.PARAGRAPH, 1, resource_path="also_by.xhtml"),
        ),
    )
    promo = DocumentSection(
        id="sec-promo",
        document_id="book-hp",
        title="Pottermore.com",
        order=4,
        source_resource_path="pottermore.xhtml",
        blocks=(
            _block("sec-promo", "b-pr-p", "Visit pottermore.com for more adventures.", BlockType.PARAGRAPH, 0, resource_path="pottermore.xhtml"),
        ),
    )
    hp2_cover = DocumentSection(
        id="sec-hp2-cover",
        document_id="book-hp",
        title="Cover",
        order=5,
        source_resource_path="hp2_cover.xhtml",
        blocks=(
            _block("sec-hp2-cover", "b-hp2-c", "", BlockType.IMAGE, 0, resource_path="hp2_cover.xhtml", attributes={"src": "cover2.jpg"}),
        ),
    )
    hp2_ch1 = DocumentSection(
        id="sec-hp2-ch1",
        document_id="book-hp",
        title="Chapter One",
        order=6,
        source_resource_path="hp2_ch01.xhtml",
        blocks=(
            _block("sec-hp2-ch1", "b-hp2-h", "Chapter One", BlockType.HEADING, 0, resource_path="hp2_ch01.xhtml"),
            _block("sec-hp2-ch1", "b-hp2-p", "Not for the first time, an argument had broken out over breakfast.", BlockType.PARAGRAPH, 1, resource_path="hp2_ch01.xhtml"),
        ),
    )
    return CanonicalDocument(
        id="book-hp",
        metadata=BookMetadata(title="Harry Potter and the Philosopher's Stone"),
        source_language="en",
        target_language="ru",
        sections=(cover, copy_front, ch1, also_by, promo, hp2_cover, hp2_ch1),
    )


def test_a2_v4_export_passes_with_backmatter_promo_and_preview_excerpt(tmp_path: Path) -> None:
    """A2 v4 validation passes without ExportBookError; backmatter gets epub:type='backmatter' & source_only; promo/preview dropped; nav deduped."""
    document = _build_hp_like_document()

    assert document.section_role(document.section("sec-also-by")) is SectionRole.BACK_MATTER
    assert document.section_role(document.section("sec-promo")) is SectionRole.PROMO_INSERT
    assert document.section_role(document.section("sec-hp2-ch1")) is SectionRole.PREVIEW_EXCERPT

    plan_ch1 = ContentPlan(version=3, profile="content-plan-v3", difficulties=())
    analyses = (
        ChapterAnalysis(
            id="a-copy",
            section_id="sec-copy",
            coverage_status=CoverageStatus.COMPLETE,
            translation_instructions="Без перевода.",
            chapter_summary="",
            treatment_plan=_plan(
                "sec-copy",
                ("b-copy-h", BlockTreatment.READ_AS_IS),
                ("b-copy-p", BlockTreatment.READ_AS_IS),
            ),
            content_plan=None,
        ),
        ChapterAnalysis(
            id="a-ch1",
            section_id="sec-ch1",
            coverage_status=CoverageStatus.COMPLETE,
            translation_instructions="Сохраняй стиль.",
            chapter_summary="Harry arrives at Privet Drive.\n\nГарри попадает на Тисовую улицу.",
            treatment_plan=_plan(
                "sec-ch1",
                ("b-ch1-h", BlockTreatment.TRANSLATE),
                ("b-ch1-p", BlockTreatment.TRANSLATE),
            ),
            content_plan=plan_ch1,
        ),
        ChapterAnalysis(
            id="a-also-by",
            section_id="sec-also-by",
            coverage_status=CoverageStatus.COMPLETE,
            translation_instructions="Без перевода.",
            chapter_summary="",
            treatment_plan=_plan(
                "sec-also-by",
                ("b-ab-h", BlockTreatment.READ_AS_IS),
                ("b-ab-p", BlockTreatment.READ_AS_IS),
            ),
            content_plan=None,
        ),
        ChapterAnalysis(
            id="a-promo",
            section_id="sec-promo",
            coverage_status=CoverageStatus.COMPLETE,
            translation_instructions="Без перевода.",
            chapter_summary="",
            treatment_plan=_plan("sec-promo", ("b-pr-p", BlockTreatment.READ_AS_IS)),
            content_plan=None,
        ),
        ChapterAnalysis(
            id="a-hp2-ch1",
            section_id="sec-hp2-ch1",
            coverage_status=CoverageStatus.COMPLETE,
            translation_instructions="Без перевода.",
            chapter_summary="",
            treatment_plan=_plan(
                "sec-hp2-ch1",
                ("b-hp2-h", BlockTreatment.READ_AS_IS),
                ("b-hp2-p", BlockTreatment.READ_AS_IS),
            ),
            content_plan=None,
        ),
    )
    results = (
        BlockProcessingResult(
            block_id="b-ch1-h",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Глава первая",
            content_evidence=ContentEvidence(plan_ch1.sha256, (), version=3),
        ),
        BlockProcessingResult(
            block_id="b-ch1-p",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Мистер и миссис Дёрсли гордились тем, что они нормальные.",
            content_evidence=ContentEvidence(plan_ch1.sha256, (), version=3),
        ),
        # Even if backmatter somehow has a stored translation, renderer must stay source-only.
        BlockProcessingResult(
            block_id="b-ab-p",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Гарри Поттер и Тайная комната.",
        ),
    )

    # Must NOT raise ExportBookError under A2 validators_version=4!
    _ensure_content_plans(
        document,
        analyses,
        results,
        english_help=False,
        validators_version=4,
        reader_level="a2",
    )

    layout = build_book_layout(
        LayoutInputs(
            document=document,
            results={r.block_id: r for r in results},
            analyses=analyses,
            concepts=(),
            reader_level="a2",
            english_help=False,
        )
    )
    target = tmp_path / "exported.epub"
    writer = EpubExportWriter()
    writer.write(
        EpubWriteRequest(
            document=document,
            target_path=str(target),
            block_results={r.block_id: r for r in results},
            learning_materials={
                "sec-ch1": LearningMaterial(
                    section_id="sec-ch1",
                    chapter_summary="Harry arrives at Privet Drive.\n\nГарри попадает на Тисовую улицу.",
                )
            },
            layout=layout,
        )
    )

    with ZipFile(target) as archive:
        names = set(archive.namelist())
        assert "OEBPS/also_by.xhtml" in names
        assert "OEBPS/pottermore.xhtml" not in names
        assert "OEBPS/hp2_cover.xhtml" not in names
        assert "OEBPS/hp2_ch01.xhtml" not in names

        also_by_root = etree.fromstring(archive.read("OEBPS/also_by.xhtml"))
        sections = also_by_root.xpath(".//x:section", namespaces=_NS)
        assert len(sections) == 1
        assert sections[0].get(f"{{{_EPUB_NS}}}type") == "backmatter"
        also_by_xml = etree.tostring(also_by_root, encoding="unicode")
        assert "linguary-previously" not in also_by_xml
        assert "Тайная комната" not in also_by_xml
        assert "Harry Potter and the Chamber of Secrets." in "".join(also_by_root.itertext())

        nav_root = etree.fromstring(archive.read("OEBPS/nav.xhtml"))
        toc_titles = [
            " ".join((el.text or "").split())
            for el in nav_root.xpath(".//x:nav[@epub:type='toc']//x:a", namespaces=_NS)
        ]
        assert toc_titles.count("Chapter One") == 1


def test_navigation_deduplicates_identical_href_and_title_entries() -> None:
    """`_navigation` removes duplicate `(href, title)` entries and duplicate preview titles."""
    document = _build_hp_like_document()
    dummy_root = etree.Element("html")
    chapters = (
        _Chapter(section_id="sec-ch1", href="ch01.xhtml", title="Chapter One", root=dummy_root),
        _Chapter(section_id="sec-ch1", href="./ch01.xhtml", title="Chapter   One", root=dummy_root),
        _Chapter(section_id="sec-hp2-ch1", href="hp2_ch01.xhtml", title="Chapter One", root=dummy_root),
        _Chapter(section_id="sec-also-by", href="also_by.xhtml", title="Also By J.K. Rowling", root=dummy_root),
    )

    nav_root = _navigation(chapters, document=document)
    links = [
        (el.get("href"), el.text)
        for el in nav_root.xpath(".//x:nav[@epub:type='toc']//x:a", namespaces=_NS)
    ]
    assert links == [
        ("ch01.xhtml", "Chapter One"),
        ("also_by.xhtml", "Also By J.K. Rowling"),
    ]


@pytest.mark.asyncio
async def test_process_chapter_skips_llm_ipa_on_non_story_sections(tmp_path: Path) -> None:
    """ProcessChapter makes 0 LLM calls on non-story sections even when pronunciation_help_enabled=True."""
    document = _build_hp_like_document()
    compact_doc = CanonicalDocument(
        id="book-ipa-skip",
        metadata=document.metadata,
        source_language="en",
        target_language="ru",
        sections=tuple(
            DocumentSection(
                id=s.id,
                document_id="book-ipa-skip",
                title=s.title,
                order=idx,
                source_resource_path=s.source_resource_path,
                blocks=s.blocks,
            )
            for idx, s in enumerate(
                (
                    document.section("sec-copy"),
                    document.section("sec-ch1"),
                    document.section("sec-also-by"),
                    document.section("sec-promo"),
                )
            )
        ),
    )

    analysis_reply = FakeReply.of_payload(
        {
            "glossary_candidates": [],
            "translation_instructions": "Сохраняй смысл.",
            "chapter_summary": "The Dursleys live on Privet Drive.",
            "treatment_plan": [
                {"source_block_id": "b1", "treatment": "READ_AS_IS"},
                {"source_block_id": "b2", "treatment": "READ_AS_IS"},
            ],
            "before_you_read": [],
            "content_plan": {
                "version": 3,
                "profile": "content-plan-v3",
                "difficulties": [],
                "before_you_read_evidence": [],
                "context_facts": [],
            },
        }
    )
    processing_reply = FakeReply.of_payload(
        {
            "blocks": [
                {"source_block_id": "b1", "treatment": "READ_AS_IS", "translated_text": None, "glossary_hints": []},
                {"source_block_id": "b2", "treatment": "READ_AS_IS", "translated_text": None, "glossary_hints": []},
            ],
            "language_notes": [],
            "content_evidence": [],
            "pronunciation_candidates": [],
        }
    )
    fake_llm = FakeLLMClient([analysis_reply, processing_reply])
    app = build_application(
        settings=AppSettings(
            llm=LLMSettings(model="synthetic", api_key="synthetic", proxy_mode="direct", max_attempts=1, staged_analysis=False),
            storage=StorageSettings(data_root=str(tmp_path / "data")),
        ),
        llm_client=fake_llm,
    )
    try:
        source = app.paths.source_epub(compact_doc.id)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"synthetic epub")
        with app.unit_of_work.transaction() as tx:
            tx.books.add(
                BookRecord(
                    compact_doc.id,
                    compact_doc.metadata,
                    compact_doc.source_language,
                    compact_doc.target_language,
                    BookStatus.IMPORTED,
                    str(source),
                    datetime.now(UTC),
                )
            )
            tx.documents.save(compact_doc)

        ChooseBookConditions(app.book_conditions, app.book_runtime)(
            compact_doc.id,
            action="reanalyze",
            expected_revision=0,
            settings_revision=0,
            confirmed=True,
            pronunciation_help_enabled=True,
            pronunciation_variant="uk",
            english_help=False,
        )
        await app.analysis.start(compact_doc.id)
        analysis_tasks = await drain_tasks(app)
        assert all(task.status is TaskStatus.SUCCEEDED for task in analysis_tasks), [
            task.last_error for task in analysis_tasks
        ]
        calls_after_analysis = len(fake_llm.requests)
        assert calls_after_analysis == 1  # only ch1 analyzed via LLM

        app.start_processing()(StartProcessingCommand(compact_doc.id))
        await app.processing.start(compact_doc.id)
        processing_tasks = await drain_tasks(app)
        assert all(task.status is TaskStatus.SUCCEEDED for task in processing_tasks), [
            task.last_error for task in processing_tasks
        ]
        # Only ch1 called LLM for processing+IPA; copyright, also_by and promo skipped LLM IPA!
        assert len(fake_llm.requests) == calls_after_analysis + 1
    finally:
        await app.aclose()


def test_empty_decoration_warnings_aggregated_into_single_book_level_warning(tmp_path: Path) -> None:
    """Empty decorations across multiple sections collapse into one book-level warning."""
    source = build_epub(
        tmp_path / "many_decorations.epub",
        documents={
            f"ch{idx:02d}.xhtml": xhtml_document(
                f"<h1>Chapter {idx}</h1><p>Paragraph {idx}.</p><div class='ornament'></div><div class='rule'></div>",
                title=f"Chapter {idx}",
            )
            for idx in range(1, 6)
        },
        toc=[(f"ch{idx:02d}.xhtml", f"Chapter {idx}") for idx in range(1, 6)],
    )

    imported = EbookLibEpubReader().read(
        EpubReadRequest(
            book_id="book-deco",
            source_path=str(source),
            target_language="ru",
        )
    )

    dropped = [
        warning
        for warning in imported.warnings
        if warning.kind is ImportWarningKind.DROPPED_BLOCK
        and "пустые декоративные элементы" in warning.message
    ]
    assert len(dropped) == 1
    assert dropped[0].section_id is None
    assert "10" in dropped[0].message
    assert "5" in dropped[0].message
    assert "ch01.xhtml" in dropped[0].message
