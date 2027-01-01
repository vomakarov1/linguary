"""Integration tests for MR P3 EPUB rendering and legend honesty of `<section class="lg-speech-guide">`."""

from __future__ import annotations

from pathlib import Path

from epub_builder import build_epub, xhtml_document
from export_pipeline import documents_of, elements, spine_hrefs

from linguary.adapters.epub import EbookLibEpubReader, EpubExportWriter, verify_exported_epub
from linguary.application.layout.book import BookLayout, ChapterLayout, LayoutInputs, build_book_layout
from linguary.application.layout.legend import LayoutFeatures, legend_lines
from linguary.application.layout.speech_guide import DEFAULT_SPEECH_GUIDE_TITLE
from linguary.application.ports.epub import EpubReadRequest, EpubWriteRequest
from linguary.domain import (
    BeforeYouReadEntry,
    BlockProcessingResult,
    BlockTreatment,
    ChapterAnalysis,
    CoverageStatus,
    LearningMaterial,
    TreatmentPlan,
)
from linguary.domain.content_plan import ContentPlan, Difficulty, RequiredPoint, SourceAnchor

_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def _chapter_doc(path: Path, suffix: str):
    href = next(item for item in spine_hrefs(path) if item.endswith(suffix))
    return documents_of(path)[f"OEBPS/{href}"]


def test_speech_guide_renders_in_chapter_front_and_legend_and_passes_verifier(
    tmp_path: Path,
) -> None:
    """End-to-end layout -> EPUB writer renders `<section class="lg-speech-guide">` cleanly and updates legend."""
    source = build_epub(
        tmp_path / "speech-guide-source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1>"
                "<p>‘Come in’ she said calmly. ‘I shan’t wait at four o’clock.’</p>"
                "<p>‘Give me tea, please,’ she added near the goblin’s counter.</p>",
                title="Chapter One",
            ),
            "chapter2.xhtml": xhtml_document(
                "<h1>Chapter Two</h1>"
                "<p>‘I’m comin’ fer yeh,’ called the stranger in the rain.</p>"
                "<p>‘Gettin’ cold, shouldn’ta lost me temper, an’ o’ course yeh’re wet.’</p>"
                "<p>‘Askin’ fer nothin’, tell ’em ter wait.’</p>"
                "<p>‘Yeh know fer sure I’m comin’, dunno why they left.’</p>",
                title="Chapter Two",
            ),
        },
        toc=[
            ("chapter1.xhtml", "Chapter One"),
            ("chapter2.xhtml", "Chapter Two"),
        ],
    )
    document = EbookLibEpubReader().read(
        EpubReadRequest(book_id="book-sg-epub", source_path=str(source), target_language="ru")
    ).document
    ch1, ch2 = document.ordered_sections
    me_block = next(block for block in ch2.ordered_blocks if "me temper" in block.text)
    start = me_block.text.index("shouldn’ta lost me temper")
    d_me = Difficulty(
        "d-me",
        (SourceAnchor(me_block.id, start, start + len("shouldn’ta lost me temper"), "shouldn’ta lost me temper"),),
        me_block.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p-me", "Просторечные сокращения: «me» вместо «my» и shouldn'ta = shouldn't have."),),
    )
    analyses = (
        ChapterAnalysis(
            id="a-ch1",
            section_id=ch1.id,
            coverage_status=CoverageStatus.COMPLETE,
            treatment_plan=TreatmentPlan(ch1.id),
            translation_instructions="",
            chapter_summary="Quiet tea at the counter.",
        ),
        ChapterAnalysis(
            id="a-ch2",
            section_id=ch2.id,
            coverage_status=CoverageStatus.COMPLETE,
            treatment_plan=TreatmentPlan(ch2.id),
            translation_instructions="",
            chapter_summary="",
            content_plan=ContentPlan(
                version=3,
                profile="content-plan-v3",
                difficulties=(d_me,),
            ),
        ),
    )
    results = {
        me_block.id: BlockProcessingResult(
            me_block.id,
            BlockTreatment.TRANSLATE,
            translated_text="— Холодает, не стоило мне выходить из себя, и конечно, ты промок.",
        )
    }
    layout = build_book_layout(
        LayoutInputs(document, results, analyses, (), reader_level="a2")
    )

    assert layout.chapters[ch1.id].speech_guides == ()
    assert len(layout.chapters[ch2.id].speech_guides) == 1
    assert "speech_guide" in layout.features.sections

    target = tmp_path / "speech-guide-out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(target),
            source_epub_path=str(source),
            block_results=results,
            learning_materials={
                ch1.id: LearningMaterial.for_chapter(
                    section_id=ch1.id,
                    before_you_read=(),
                    chapter_summary="Quiet tea at the counter.",
                    language_notes=(),
                ),
                ch2.id: LearningMaterial.for_chapter(
                    section_id=ch2.id,
                    before_you_read=(BeforeYouReadEntry("for sure", "наверняка"),),
                    chapter_summary="",
                    language_notes=(),
                ),
            },
            layout=layout,
        )
    )

    assert verify_exported_epub(target, expected_spine=spine_hrefs(target)) == ()

    # Chapter 1 has no speech guide.
    ch1_root = _chapter_doc(target, "chapter1.xhtml")
    assert not any(
        el.get("class") == "lg-speech-guide" for el in elements(ch1_root, "section")
    )

    # Chapter 2 renders `<section class="lg-speech-guide">` inside `<section class="lg-front">` after `previously`.
    ch2_root = _chapter_doc(target, "chapter2.xhtml")
    ch2_chapter = next(
        el for el in elements(ch2_root, "section") if el.get(_EPUB_TYPE) == "chapter"
    )
    front = next(el for el in ch2_chapter if el.get("class") == "lg-front")
    assert [child.get("class") for child in front] == [
        "linguary-previously",
        "lg-speech-guide",
    ]
    guide_sec = front[1]
    assert guide_sec.get("lang") == "ru"
    assert guide_sec.get(_XML_LANG) == "ru"
    assert "".join(elements(guide_sec, "h3")[0].itertext()) == DEFAULT_SPEECH_GUIDE_TITLE
    guide_text = "".join(guide_sec.itertext())
    assert "в своей речи используйте стандартные формы справа" in guide_text
    assert "comin’ → coming" in guide_text
    assert "fer = for" in guide_text
    assert "yeh = you" in guide_text
    assert "me = my" in guide_text
    assert "shan’t" not in guide_text
    assert "goblin" not in guide_text

    # Legend honestly mentions `«Особенности разговорной речи»`.
    legend_text = "".join(_chapter_doc(target, "legend.xhtml").itertext())
    assert "«Особенности разговорной речи»" in legend_text
    assert "«Previously in…»" in legend_text


def test_legend_honesty_drops_speech_guide_when_no_chapter_renders_it(
    tmp_path: Path,
) -> None:
    """`_effective_legend_lines` strips `speech_guide` from `legend.xhtml` if no rendered chapter has `.lg-speech-guide`."""
    source = build_epub(
        tmp_path / "honest-sg-source.epub",
        documents={
            "chapter1.xhtml": xhtml_document(
                "<h1>Chapter One</h1><p>A quiet morning.</p>",
                title="Chapter One",
            ),
        },
        toc=[("chapter1.xhtml", "Chapter One")],
    )
    document = EbookLibEpubReader().read(
        EpubReadRequest(book_id="book-sg-honest", source_path=str(source), target_language="ru")
    ).document
    ch1 = document.ordered_sections[0]
    features = LayoutFeatures(
        has_translation=True,
        has_notes=False,
        labels=frozenset(),
        has_ipa=False,
        has_poems=False,
        has_speakers=False,
        sections=frozenset({"speech_guide"}),
    )
    layout = BookLayout(
        chapters={ch1.id: ChapterLayout(ch1.id, 1, {}, (), ())},
        legend=legend_lines(features),
        ipa_key=(),
        who_is_who=(),
        features=features,
    )
    target = tmp_path / "honest-sg-out.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=document,
            target_path=str(target),
            source_epub_path=str(source),
            layout=layout,
        )
    )
    assert verify_exported_epub(target, expected_spine=spine_hrefs(target)) == ()
    legend_text = "".join(_chapter_doc(target, "legend.xhtml").itertext())
    assert "«Особенности разговорной речи»" not in legend_text
    assert "Строка с линией слева" in legend_text
