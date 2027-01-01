from dataclasses import replace

from linguary.application.illustration_anchors import resolve_text_evidence
from linguary.application.illustration_dto import TextEvidenceDTO
from linguary.domain import (
    BlockType,
    DocumentBlock,
    InlineAnnotation,
    InlineAnnotationType,
    SourceReference,
    SupportStatus,
)
from linguary.domain.illustrations import format_position_key


def test_evidence_selects_numbered_span_in_visible_quote_and_keeps_source_offsets() -> None:
    block = DocumentBlock(
        id="block", section_id="section", type=BlockType.PARAGRAPH, order=0,
        text="First a tall keeper1, then a tall keeper — again.",
        source_reference=SourceReference("chapter.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED,
        inline_annotations=(
            InlineAnnotation(type=InlineAnnotationType.FOOTNOTE_REFERENCE, start=19, end=20, target="fn-1"),
        ),
    )
    evidence = TextEvidenceDTO(
        block.id, "First a tall keeper, then a tall keeper - again.", "tall keeper", 2,
    )
    result = resolve_text_evidence(block, evidence, section_order=2, block_order=4)
    start = block.text.rindex("tall keeper")
    end = start + len("tall keeper")
    assert result.anchor is not None
    assert (result.anchor.start, result.anchor.end, result.anchor.quote) == (start, end, "tall keeper")
    assert result.position_key == format_position_key(2, 4, start)
    assert result.known_at_position_key == format_position_key(2, 4, end)

    missing = replace(evidence, evidence_occurrence=3)
    out_of_range = resolve_text_evidence(block, missing, section_order=2, block_order=4)
    assert (out_of_range.status, out_of_range.evidence_match_count) == ("missing", 2)
    ambiguous = replace(evidence, quote="tall keeper", evidence_occurrence=1)
    assert resolve_text_evidence(block, ambiguous, section_order=2, block_order=4).status == "ambiguous"


def test_exact_evidence_is_not_shadowed_by_earlier_typography_variant() -> None:
    block = DocumentBlock(
        id="block", section_id="section", type=BlockType.PARAGRAPH, order=0,
        text="Alice's coat was missing. Alice’s coat was found.",
        source_reference=SourceReference("chapter.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED,
    )
    evidence = TextEvidenceDTO(block.id, block.text, "Alice’s coat", 1)
    result = resolve_text_evidence(block, evidence, section_order=0, block_order=0)
    assert result.anchor is not None
    assert result.anchor.start == block.text.index("Alice’s")
    assert result.anchor.quote == evidence.evidence_text
    assert result.evidence_match_count == 1
